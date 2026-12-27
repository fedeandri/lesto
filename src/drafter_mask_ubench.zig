//! Drafter attention ubench: one query row's attention on Gemma 4 26B-A4B's two attention shapes, timed in four arms at
//! matched key lengths, to price an array-masked drafter attention against today's maskless one.
//!
//! Cells: s1024 (sliding: 8 KV heads, head dim 256) and g1024, g8192, g16384 (global: 2 KV heads, head dim 512, K and V
//! the same array as in serving); 16 query heads, one query row, bf16, scale 1.0 (the drafter's).
//! Arms, one attention call per unit:
//!   today       the served one-row route over L keys as src/drafter.zig calls it (decode_attn_onerow_served.sdpa,
//!               MLX fast SDPA with no mask when the route declines);
//!   long        the same over L + 2 keys, no mask;
//!   masked      MLX fast SDPA over L + 2 keys with a bool array mask keeping the first L keys, built inside the unit
//!               from a device int32 scalar holding L (a constant arange compared against it);
//!   masked_pre  the same with the mask built once before timing.
//! DRAFTER_MASK_UBENCH=1 times every variant for DRAFTER_MASK_ROUNDS rounds (1 to 64, default 6); otherwise the test runs
//! the setup check only (each arm once per cell, route counters, identity records) and passes.
//!
//! Records (one line each, `[drafter-mask] ` then key=value fields):
//!   variant name=<cell>_<arm> cell=<cell> arm=<arm> hk=<n> hd=<n> keys=<view keys> copies=<n>
//!   ident cell=<cell> masked_vs_today_elements=<n> masked_vs_today_differing=<n> pre_vs_masked_differing=<n>
//!   setup route cell=<cell> arm=<arm> taken=<n> declined=<n> ok=<bool>
//!   setup check passed variants=16                       (setup only)
//!   start rounds=<n> variants=16 units=<n> unit=us_marginal_wall
//!   rec round=<r> var=<name> t0_ms=<ms> t1_ms=<ms> us=<f> chain_us=<f> taken=<n> declined=<n> ok=<bool>
//!   done rounds=<n> checks_failed=<n>
//!   failed step=<step> var=<name> keys=<n> err=<error name>
const std = @import("std");
const mlx = @import("mlx.zig");
const onerow = @import("decode_attn_onerow_served.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const HQ: c_int = 16;
const MIN_KEYS: c_int = 4096;
const EXTRA: c_int = 2; // verify rows past the accepted ones a draft-ahead view holds at most (block 3)
const KEY0: c_int = 5; // a strided view into a larger cache buffer, as served
const PAD: c_int = 37;
const MAX_COPIES: usize = 48;
const MAX_ROUNDS: usize = 64;
const UB_WARM = 1;
const UB_BATCHES = 5;
const UB_SMALL = 4;
const UB_LARGE = 20;
const UB_UNITS: u64 = (UB_WARM + UB_BATCHES) * (UB_SMALL + UB_LARGE);

const Shape = struct { hk: c_int, hd: c_int, k_eq_v: bool };
const SLIDING = Shape{ .hk = 8, .hd = 256, .k_eq_v = false };
const GLOBAL = Shape{ .hk = 2, .hd = 512, .k_eq_v = true };

const Cell = struct { tag: []const u8, shape: Shape, keys: c_int };
const CELLS = [_]Cell{
    .{ .tag = "s1024", .shape = SLIDING, .keys = 1024 },
    .{ .tag = "g1024", .shape = GLOBAL, .keys = 1024 },
    .{ .tag = "g8192", .shape = GLOBAL, .keys = 8192 },
    .{ .tag = "g16384", .shape = GLOBAL, .keys = 16384 },
};

const Arm = enum { today, long, masked, masked_pre };
const ARMS = [_]Arm{ .today, .long, .masked, .masked_pre };

const Var = struct { name: []const u8, cell: usize, arm: Arm };
const VARS: [CELLS.len * ARMS.len]Var = blk: {
    @setEvalBranchQuota(100_000);
    var arr: [CELLS.len * ARMS.len]Var = undefined;
    for (CELLS, 0..) |c, ci| {
        for (ARMS, 0..) |a, ai| {
            arr[ci * ARMS.len + ai] = .{ .name = std.fmt.comptimePrint("{s}_{s}", .{ c.tag, @tagName(a) }), .cell = ci, .arm = a };
        }
    }
    break :blk arr;
};

const Cursor = struct {
    step: []const u8 = "init",
    name: []const u8 = "-",
    keys: c_int = 0,
    fn at(self: *Cursor, step: []const u8, name: []const u8, keys: c_int) void {
        self.step = step;
        self.name = name;
        self.keys = keys;
    }
};

fn viewKeys(cell: Cell, arm: Arm) c_int {
    return if (arm == .today) cell.keys else cell.keys + EXTRA;
}

/// The route rule both the setup and the timed units are checked against, for `n` calls.
fn routeOk(cell: Cell, arm: Arm, taken: u64, declined: u64, n: u64) bool {
    return switch (arm) {
        .masked, .masked_pre => taken == 0 and declined == 0,
        .today, .long => blk: {
            if (cell.shape.hk != GLOBAL.hk) break :blk taken == 0 and (declined == 0 or declined == n);
            if (viewKeys(cell, arm) >= MIN_KEYS) break :blk taken == n and declined == 0;
            break :blk taken == 0 and declined == n;
        },
    };
}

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

/// A [1, hk, kl, hd] view starting at key KEY0 of a [1, hk, kl + PAD, hd] buffer.
fn kvView(rnd: std.Random, sh: Shape, kl: c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const buf = try randBf16(rnd, &[_]c_int{ 1, sh.hk, kl + PAD, sh.hd }, scale, s);
    defer _ = mlx.mlx_array_free(buf);
    const start = [_]c_int{ 0, 0, KEY0, 0 };
    const stop = [_]c_int{ 1, sh.hk, KEY0 + kl, sh.hd };
    const step = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &start, 4, &stop, 4, &step, 4, s));
    return out;
}

/// A view's first `kl` keys (the today arm reads the same data as the long ones, minus the last EXTRA rows).
fn headKeys(a: mlx.mlx_array, kl: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    const start = [_]c_int{ 0, 0, 0, 0 };
    const stop = [_]c_int{ sh[0], sh[1], kl, sh[3] };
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

/// bool [1, 1, 1, n]: true for the first `valid` keys, `valid` being a device int32 scalar.
fn buildMask(idx: mlx.mlx_array, valid: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_less(&out, idx, valid, s));
    return out;
}

/// One cell's inputs: `long` views (L + EXTRA keys) rotated across copies, their L-key heads, q, the mask parts.
const Bench = struct {
    cell: Cell,
    q0: mlx.mlx_array = .{ .ctx = null },
    ks: [MAX_COPIES]mlx.mlx_array = undefined,
    vs: [MAX_COPIES]mlx.mlx_array = undefined,
    kh: [MAX_COPIES]mlx.mlx_array = undefined,
    vh: [MAX_COPIES]mlx.mlx_array = undefined,
    n: usize = 0,
    idx: mlx.mlx_array = .{ .ctx = null },
    valid: mlx.mlx_array = .{ .ctx = null },
    mask_pre: mlx.mlx_array = .{ .ctx = null },
    rot: usize = 0,

    fn deinit(b: *Bench) void {
        for (0..b.n) |i| {
            _ = mlx.mlx_array_free(b.ks[i]);
            _ = mlx.mlx_array_free(b.kh[i]);
            if (!b.cell.shape.k_eq_v) {
                _ = mlx.mlx_array_free(b.vs[i]);
                _ = mlx.mlx_array_free(b.vh[i]);
            }
        }
        b.n = 0;
        for ([_]*mlx.mlx_array{ &b.q0, &b.idx, &b.valid, &b.mask_pre }) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
            a.* = .{ .ctx = null };
        }
    }

    fn call(b: *Bench, arm: Arm, q: mlx.mlx_array, c: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const i = c % b.n;
        return switch (arm) {
            .today => servedCall(s, q, b.kh[i], b.vh[i]),
            .long => servedCall(s, q, b.ks[i], b.vs[i]),
            .masked => blk: {
                const m = try buildMask(b.idx, b.valid, s);
                defer _ = mlx.mlx_array_free(m);
                break :blk sdpaMasked(s, q, b.ks[i], b.vs[i], m);
            },
            .masked_pre => sdpaMasked(s, q, b.ks[i], b.vs[i], b.mask_pre),
        };
    }
};

fn copiesFor(cell: Cell, timing: bool) usize {
    if (!timing) return 1;
    const kb: f64 = @as(f64, @floatFromInt(cell.shape.hk)) * @as(f64, @floatFromInt(cell.keys + EXTRA)) * @as(f64, @floatFromInt(cell.shape.hd)) * 2.0;
    return std.math.clamp(@as(usize, @intFromFloat(@ceil(64e6 / kb))), 2, MAX_COPIES);
}

fn setupBench(b: *Bench, rnd: std.Random, timing: bool, s: mlx.mlx_stream) !void {
    const cell = b.cell;
    const kl_long = cell.keys + EXTRA;
    const nc = copiesFor(cell, timing);
    for (0..nc) |i| {
        b.ks[i] = try kvView(rnd, cell.shape, kl_long, 0.1, s);
        b.vs[i] = if (cell.shape.k_eq_v) b.ks[i] else kvView(rnd, cell.shape, kl_long, 1.0, s) catch |e| {
            _ = mlx.mlx_array_free(b.ks[i]);
            return e;
        };
        b.kh[i] = try headKeys(b.ks[i], cell.keys, s);
        b.vh[i] = if (cell.shape.k_eq_v) b.kh[i] else try headKeys(b.vs[i], cell.keys, s);
        b.n = i + 1;
    }
    b.q0 = try qArray(rnd, cell.shape.hd, s);
    var ar = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar);
    try mlx.check(mlx.mlx_arange(&ar, 0, @floatFromInt(kl_long), 1, .int32, s));
    b.idx = mlx.mlx_array_new();
    const ish = [_]c_int{ 1, 1, 1, kl_long };
    try mlx.check(mlx.mlx_reshape(&b.idx, ar, &ish, 4, s));
    const lv: i32 = cell.keys;
    const one = [_]c_int{1};
    b.valid = mlx.mlx_array_new_data(&lv, &one, 1, .int32);
    b.mask_pre = try buildMask(b.idx, b.valid, s);
    var all: [4 * MAX_COPIES + 4]mlx.mlx_array = undefined;
    var na: usize = 0;
    for (0..b.n) |i| {
        all[na] = b.ks[i];
        all[na + 1] = b.vs[i];
        all[na + 2] = b.kh[i];
        all[na + 3] = b.vh[i];
        na += 4;
    }
    all[na] = b.q0;
    all[na + 1] = b.idx;
    all[na + 2] = b.valid;
    all[na + 3] = b.mask_pre;
    na += 4;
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

/// Wall ns of one dependent chain of `calls` units (`arm` null: the chain ops alone).
fn batchNs(b: *Bench, arm: ?Arm, calls: usize, s: mlx.mlx_stream) !u64 {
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
        const c = b.rot;
        b.rot +%= 1;
        const y = try b.call(a, x, c, s);
        defer _ = mlx.mlx_array_free(y);
        const nx = try chainNext(b.q0, y, s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn medianNs(b: *Bench, arm: ?Arm, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [UB_BATCHES]u64 = undefined;
    for (0..UB_WARM + UB_BATCHES) |i| {
        const v = try batchNs(b, arm, calls, s);
        if (i >= UB_WARM) t[i - UB_WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[UB_BATCHES / 2]);
}

/// Marginal us per unit: the slope between UB_SMALL and UB_LARGE units cancels the fixed eval cost.
fn marginalUs(b: *Bench, arm: ?Arm, s: mlx.mlx_stream) !f64 {
    const small = try medianNs(b, arm, UB_SMALL, s);
    const large = try medianNs(b, arm, UB_LARGE, s);
    return (large - small) / @as(f64, UB_LARGE - UB_SMALL) / 1000.0;
}

fn parseRounds(raw: ?[*:0]const u8) !usize {
    const p = raw orelse return 6;
    const str = std.mem.span(p);
    if (str.len == 0 or str.len > 2) return error.TestBadRounds;
    for (str) |ch| {
        if (ch < '0' or ch > '9') return error.TestBadRounds;
    }
    const n = std.fmt.parseInt(usize, str, 10) catch return error.TestBadRounds;
    if (n < 1 or n > MAX_ROUNDS) return error.TestBadRounds;
    return n;
}

fn body(cur: *Cursor) !void {
    cur.at("check_gpu_backend", "-", 0);
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    cur.at("check_gpu_class", "-", 0);
    if (!try gpuClassS()) return error.SkipZigTest;
    cur.at("check_routing_switch", "-", 0);
    if (std.c.getenv("MLX_SDPA_BLOCKS") != null or std.c.getenv("MLX_SDPA_D512_MIN_KL") != null) return error.TestRoutingSwitchSet;
    const timing = blk: {
        const g = std.c.getenv("DRAFTER_MASK_UBENCH") orelse break :blk false;
        break :blk std.mem.eql(u8, std.mem.span(g), "1");
    };
    cur.at("parse_rounds", "-", 0);
    const rounds: usize = if (timing) try parseRounds(std.c.getenv("DRAFTER_MASK_ROUNDS")) else 1;

    const prev_on = onerow.test_on;
    const prev_min = onerow.test_min_keys;
    defer {
        onerow.test_on = prev_on;
        onerow.test_min_keys = prev_min;
    }
    onerow.test_on = true;
    onerow.test_min_keys = MIN_KEYS;

    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var prng = std.Random.DefaultPrng.init(0xDAB1_0001);
    const rnd = prng.random();

    var benches: [CELLS.len]Bench = undefined;
    var made: usize = 0;
    defer for (benches[0..made]) |*b| b.deinit();

    var setup_failed: usize = 0;
    for (CELLS, 0..) |cell, ci| {
        cur.at("setup_inputs", cell.tag, cell.keys);
        benches[ci] = .{ .cell = cell };
        made = ci + 1;
        try setupBench(&benches[ci], rnd, timing, s);
        const nc = benches[ci].n;
        for (ARMS) |a| {
            std.debug.print("[drafter-mask] variant name={s}_{s} cell={s} arm={s} hk={d} hd={d} keys={d} copies={d}\n", .{ cell.tag, @tagName(a), cell.tag, @tagName(a), cell.shape.hk, cell.shape.hd, viewKeys(cell, a), nc });
        }
        var outs: [ARMS.len]mlx.mlx_array = undefined;
        var no: usize = 0;
        defer for (outs[0..no]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        for (ARMS, 0..) |a, ai| {
            cur.at("setup_call", @tagName(a), viewKeys(cell, a));
            const tk0 = onerow.taken;
            const dc0 = onerow.declined;
            outs[ai] = try benches[ci].call(a, benches[ci].q0, 0, s);
            no = ai + 1;
            try evalAll(&[_]mlx.mlx_array{outs[ai]});
            const tk = onerow.taken - tk0;
            const dc = onerow.declined - dc0;
            const ok = routeOk(cell, a, tk, dc, 1);
            if (!ok) setup_failed += 1;
            std.debug.print("[drafter-mask] setup route cell={s} arm={s} taken={d} declined={d} ok={}\n", .{ cell.tag, @tagName(a), tk, dc, ok });
        }
        cur.at("setup_identity", cell.tag, cell.keys);
        var t_today = bit_identity.Bf16Tally{};
        try t_today.add(outs[@intFromEnum(Arm.masked)], outs[@intFromEnum(Arm.today)], s);
        var t_pre = bit_identity.Bf16Tally{};
        try t_pre.add(outs[@intFromEnum(Arm.masked_pre)], outs[@intFromEnum(Arm.masked)], s);
        if (t_pre.elements_differing != 0) setup_failed += 1;
        std.debug.print("[drafter-mask] ident cell={s} masked_vs_today_elements={d} masked_vs_today_differing={d} pre_vs_masked_differing={d}\n", .{ cell.tag, t_today.elements, t_today.elements_differing, t_pre.elements_differing });
    }
    cur.at("setup_verify", "-", 0);
    if (setup_failed != 0) return error.TestDrafterMaskSetupFailed;
    if (!timing) {
        std.debug.print("[drafter-mask] setup check passed variants={d}\n", .{VARS.len});
        return;
    }

    std.debug.print("[drafter-mask] start rounds={d} variants={d} units={d} unit=us_marginal_wall\n", .{ rounds, VARS.len, UB_UNITS });
    var checks_failed: usize = 0;
    for (0..rounds) |round| {
        for (0..VARS.len) |j| {
            const v = VARS[if (round % 2 == 0) j else VARS.len - 1 - j];
            const b = &benches[v.cell];
            const cell = CELLS[v.cell];
            const t0 = io_util.nowMs(io);
            cur.at("time_chain", v.name, viewKeys(cell, v.arm));
            const chain_us = try marginalUs(b, null, s);
            const tk0 = onerow.taken;
            const dc0 = onerow.declined;
            cur.at("time_arm", v.name, viewKeys(cell, v.arm));
            const us = try marginalUs(b, v.arm, s) - chain_us;
            const t1 = io_util.nowMs(io);
            const tk = onerow.taken - tk0;
            const dc = onerow.declined - dc0;
            const ok = routeOk(cell, v.arm, tk, dc, UB_UNITS);
            if (!ok) checks_failed += 1;
            std.debug.print("[drafter-mask] rec round={d} var={s} t0_ms={d} t1_ms={d} us={d:.3} chain_us={d:.3} taken={d} declined={d} ok={}\n", .{ round, v.name, t0, t1, us, chain_us, tk, dc, ok });
        }
    }
    std.debug.print("[drafter-mask] done rounds={d} checks_failed={d}\n", .{ rounds, checks_failed });
    cur.at("done_check", "-", 0);
    if (checks_failed != 0) return error.TestDrafterMaskChecksFailed;
}

test "drafter-mask ubench: one-row drafter attention, served route against an array mask at matched key lengths (DRAFTER_MASK_UBENCH=1 times; otherwise a setup check)" {
    var cur: Cursor = .{};
    body(&cur) catch |e| {
        if (e != error.SkipZigTest) {
            std.debug.print("[drafter-mask] failed step={s} var={s} keys={d} err={s}\n", .{ cur.step, cur.name, cur.keys, @errorName(e) });
        }
        return e;
    };
}
