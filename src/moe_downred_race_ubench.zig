//! The MoE down race (`moe_downred_race.zig`): its identity test and its timing ubench. Both turn the test switch
//! `moe_affine4.drrace_override` on only around the race arm's calls, and off again before they return.
//!
//!   - identity (filter `drrace identity`): Gemma 4 26B-A4B's geometry (hidden 2,816, inter 704, group size 64, 128
//!     experts, bf16), fresh random banks every 16 calls and fresh activations, scores and picks each call, over a cycle of
//!     pick kinds: 2 and 3 rows at top 8 with rows sharing no, some or all of their experts (the served kinds), then 4 and
//!     8 rows, top 6, and rows with fewer experts than top-k (their unused slots hold indices past the bank and their
//!     activation rows hold NaN), each kind under four variants (per-expert scale on or off, gated shared expert on or off;
//!     served: scale on, shared off). For every subset of the version's `ideasUsed()`, the empty one included, the hook's
//!     output against `moe_affine4.downredRowsCurrent`, and, for the full set, `decodeRowsAct` end to end with the switch
//!     on against it off; each folded into a Bf16Tally that needs a million elements. A subset the hook declines on every
//!     served call is reported as not separable and not compared; the full set must take served calls.
//!       zig build test -Doptimize=ReleaseFast -Dtest-filter="drrace identity" --summary all
//!   - timing ubench (filter `drrace ubench`, DRRACE_UBENCH=1, else skipped): three pick shapes (2 rows at top 8 sharing 3
//!     experts, union 13; 2 rows sharing none, union 16; 3 rows, union 17), 128-expert random 4-bit banks in two copies
//!     (each copy about 380 MB, past the M4 Pro's caches) and 64 pick tables a shape, cycled; the served variant (per-expert
//!     scale on, no shared expert); arms `cur` (the current kernel), `race` (the hook with every idea it uses) and, when it
//!     uses two or more, one arm a used idea alone (`race_union_rows`, `race_split_slots`, `race_wide_loads`); forms `dr`
//!     (the down dispatch alone, on fixed activations) and `layer` (gate-up then down, through `decodeRowsAct`); dependent
//!     chains (each unit's input waits on the one before); arms interleaved within each round, their order reversed every
//!     other round; every record timestamped (t0_ms, t1_ms) so the lab's reader classifies each window's GPU clock state
//!     from the clock samples taken beside it. DRRACE_ROUNDS sets the rounds (1 to 64, default 9).
//!       DRRACE_UBENCH=1 zig build test -Doptimize=ReleaseFast -Dtest-filter="drrace ubench" --summary all
const std = @import("std");
const mlx = @import("mlx.zig");
const ma = @import("moe_affine4.zig");
const race = @import("moe_downred_race.zig");
const bit_identity = @import("bit_identity.zig");
const io_util = @import("io_util.zig");

const E: c_int = 128;
const H: c_int = 2816;
const I: c_int = 704;
const GS: c_int = 64;
const NE: usize = 128; // E as an index bound
const MAX_NT = 8;
const MAX_TOPK = 8;

fn randKey(rnd: std.Random) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    return key;
}

fn randBf16(rnd: std.Random, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const key = try randKey(rnd);
    defer _ = mlx.mlx_array_free(key);
    const lo = mlx.mlx_array_new_float(-scale);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, shape.ptr, shape.len, .float32, key, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, u, .bfloat16, s));
    return out;
}

/// A random 4-bit affine bank [E, rows, cols]: uniform words (every nibble 0 to 15), scales and biases [E, rows, cols / GS].
fn randBank(rnd: std.Random, rows: c_int, cols: c_int, s: mlx.mlx_stream) !ma.Bank {
    const key = try randKey(rnd);
    defer _ = mlx.mlx_array_free(key);
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_bits(&w, &[_]c_int{ E, rows, @divExact(cols, 8) }, 3, 4, key, s));
    const sc = try randBf16(rnd, &[_]c_int{ E, rows, @divExact(cols, GS) }, 0.02, s);
    errdefer _ = mlx.mlx_array_free(sc);
    const bi = try randBf16(rnd, &[_]c_int{ E, rows, @divExact(cols, GS) }, 0.1, s);
    const b: ma.Bank = .{ .w = w, .s = sc, .b = bi };
    try evalAll(&[_]mlx.mlx_array{ b.w, b.s, b.b });
    return b;
}

fn freeBank(b: ma.Bank) void {
    _ = mlx.mlx_array_free(b.w);
    _ = mlx.mlx_array_free(b.s);
    _ = mlx.mlx_array_free(b.b);
}

fn evalAll(outs: []const mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

/// A bf16 table over every 16-bit pattern: GELU-tanh (Gemma 4's activation, in f64, rounded once) or, with `identity`,
/// each pattern mapped to itself.
fn actTable(identity: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    const NT: usize = 1 << 16;
    const tb = try std.testing.allocator.alloc(f32, NT);
    defer std.testing.allocator.free(tb);
    for (tb, 0..) |*v, i| {
        const xf: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        if (identity) {
            v.* = xf;
            continue;
        }
        const xv: f64 = @floatCast(xf);
        const gv = 0.5 * xv * (1.0 + std.math.tanh(0.7978845608028654 * (xv + 0.044715 * xv * xv * xv)));
        v.* = if (std.math.isFinite(gv)) @floatCast(gv) else xf;
    }
    const t32 = mlx.mlx_array_new_data(tb.ptr, &[_]c_int{@intCast(NT)}, 1, .float32);
    defer _ = mlx.mlx_array_free(t32);
    var table = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(table);
    try mlx.check(mlx.mlx_astype(&table, t32, .bfloat16, s));
    try evalAll(&[_]mlx.mlx_array{table});
    return table;
}

/// One call's picks: `idx` [nt * topk] (row t's experts in slots 0 .. ks[t] - 1, the rest past the bank), `ks` [nt].
const Picks = struct {
    nt: usize,
    topk: usize,
    idx: [MAX_NT * MAX_TOPK]u32 = undefined,
    ks: [MAX_NT]u32 = undefined,

    fn union_size(self: *const Picks) usize {
        var seen: [NE]bool = @splat(false);
        var n: usize = 0;
        for (0..self.nt) |t| {
            for (0..self.ks[t]) |e| {
                const v = self.idx[t * self.topk + e];
                if (!seen[v]) {
                    seen[v] = true;
                    n += 1;
                }
            }
        }
        return n;
    }
};

/// Row 0 takes `topk` random distinct experts; each later row takes `shared[t]` experts drawn from the union of the rows
/// before it (all of them when the union is smaller) and fills its other slots with experts no earlier row picked; each
/// row's slots are then shuffled. With `mixed`, row t keeps only its first ks[t] slots (1 to topk) and the rest hold an
/// index past the bank.
fn fillPicks(rnd: std.Random, nt: usize, topk: usize, shared: []const usize, mixed: bool) Picks {
    var p = Picks{ .nt = nt, .topk = topk };
    var used: [NE]bool = @splat(false);
    var uni: [MAX_NT * MAX_TOPK]u32 = undefined;
    var n_uni: usize = 0;
    for (0..nt) |t| {
        var row: [MAX_TOPK]u32 = undefined;
        var n: usize = 0;
        var mine: [NE]bool = @splat(false);
        if (t > 0) {
            // draw shared[t] distinct experts from the union so far
            var pool: [MAX_NT * MAX_TOPK]u32 = undefined;
            @memcpy(pool[0..n_uni], uni[0..n_uni]);
            rnd.shuffle(u32, pool[0..n_uni]);
            const want = @min(@min(shared[t], topk), n_uni);
            for (pool[0..want]) |v| {
                row[n] = v;
                mine[v] = true;
                n += 1;
            }
        }
        while (n < topk) {
            const v = rnd.uintLessThan(u32, @intCast(E));
            if (used[v] or mine[v]) continue;
            row[n] = v;
            mine[v] = true;
            n += 1;
        }
        rnd.shuffle(u32, row[0..topk]);
        for (row[0..topk]) |v| {
            if (!used[v]) {
                used[v] = true;
                uni[n_uni] = v;
                n_uni += 1;
            }
        }
        p.ks[t] = if (mixed) 1 + rnd.uintLessThan(u32, @intCast(topk)) else @intCast(topk);
        for (0..topk) |e| p.idx[t * topk + e] = if (e < p.ks[t]) row[e] else @intCast(E + 1000 + @as(c_int, @intCast(e)));
    }
    return p;
}

const Kind = struct {
    name: []const u8,
    nt: usize,
    topk: usize,
    /// experts row t draws from the rows before it (index 0 unused); `same`: every row a permutation of row 0
    shared: [MAX_NT]usize = @splat(0),
    same: bool = false,
    mixed: bool = false,
    /// a shape the default verify serves (2 or 3 rows at top 8, every slot used)
    served: bool,
};

/// The identity test's cycle of pick kinds.
const KINDS = [_]Kind{
    .{ .name = "r2_top8_share3", .nt = 2, .topk = 8, .shared = .{ 0, 3, 0, 0, 0, 0, 0, 0 }, .served = true },
    .{ .name = "r2_top8_share0", .nt = 2, .topk = 8, .served = true },
    .{ .name = "r2_top8_same", .nt = 2, .topk = 8, .same = true, .served = true },
    .{ .name = "r2_top8_share6", .nt = 2, .topk = 8, .shared = .{ 0, 6, 0, 0, 0, 0, 0, 0 }, .served = true },
    .{ .name = "r3_top8_union17", .nt = 3, .topk = 8, .shared = .{ 0, 3, 4, 0, 0, 0, 0, 0 }, .served = true },
    .{ .name = "r3_top8_share0", .nt = 3, .topk = 8, .served = true },
    .{ .name = "r3_top8_same", .nt = 3, .topk = 8, .same = true, .served = true },
    .{ .name = "r3_top8_mixedk", .nt = 3, .topk = 8, .shared = .{ 0, 4, 4, 0, 0, 0, 0, 0 }, .mixed = true, .served = false },
    .{ .name = "r3_top6_share2", .nt = 3, .topk = 6, .shared = .{ 0, 2, 2, 0, 0, 0, 0, 0 }, .served = false },
    .{ .name = "r4_top8_share3", .nt = 4, .topk = 8, .shared = .{ 0, 3, 3, 3, 0, 0, 0, 0 }, .served = false },
    .{ .name = "r8_top8_share4", .nt = 8, .topk = 8, .shared = .{ 0, 4, 4, 4, 4, 4, 4, 4 }, .served = false },
    .{ .name = "r2_top8_mixedk", .nt = 2, .topk = 8, .shared = .{ 0, 5, 0, 0, 0, 0, 0, 0 }, .mixed = true, .served = false },
};

/// The identity test's variants: per-expert scale (`pes`) and gated shared expert (`shared`); the served one is pes on,
/// shared off.
const Variant = struct { name: []const u8, pes: bool, shared: bool };
const VARIANTS = [_]Variant{
    .{ .name = "pes_on_shared_off", .pes = true, .shared = false },
    .{ .name = "pes_off_shared_off", .pes = false, .shared = false },
    .{ .name = "pes_on_shared_on", .pes = true, .shared = true },
    .{ .name = "pes_off_shared_on", .pes = false, .shared = true },
};

fn picksFor(rnd: std.Random, k: Kind) Picks {
    if (!k.same) return fillPicks(rnd, k.nt, k.topk, &k.shared, k.mixed);
    var sh: [MAX_NT]usize = @splat(k.topk);
    sh[0] = 0;
    // each later row draws all topk experts from the union so far, which is row 0's set
    return fillPicks(rnd, k.nt, k.topk, &sh, k.mixed);
}

/// Activations [nt * topk, I] in bf16: the rows the picks use hold uniform values in (-2, 2) (an f32 truncated to bf16),
/// the unused rows (slots at or past ks[t]) hold NaN, so a kernel that reads them changes the output.
fn hostAct(rnd: std.Random, p: *const Picks) !mlx.mlx_array {
    const n = p.nt * p.topk * @as(usize, @intCast(I));
    const buf = try std.testing.allocator.alloc(u16, n);
    defer std.testing.allocator.free(buf);
    for (0..p.nt) |t| {
        for (0..p.topk) |e| {
            const row = buf[(t * p.topk + e) * @as(usize, @intCast(I)) ..][0..@as(usize, @intCast(I))];
            for (row) |*v| {
                if (e < p.ks[t]) {
                    const f: f32 = rnd.float(f32) * 4.0 - 2.0;
                    v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
                } else {
                    v.* = 0x7FC0;
                }
            }
        }
    }
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(p.nt * p.topk), I }, 2, .bfloat16);
}

/// The ideas as a 3-bit mask (union_rows 1, split_slots 2, wide_loads 4) and back.
fn maskOf(i: ma.DownRaceIdeas) u3 {
    return @as(u3, @intFromBool(i.union_rows)) | (@as(u3, @intFromBool(i.split_slots)) << 1) | (@as(u3, @intFromBool(i.wide_loads)) << 2);
}
fn ideasOf(m: u3) ma.DownRaceIdeas {
    return .{ .union_rows = m & 1 != 0, .split_slots = m & 2 != 0, .wide_loads = m & 4 != 0 };
}
fn ideasName(m: u3, buf: []u8) []const u8 {
    if (m == 0) return "none";
    return std.fmt.bufPrint(buf, "{s}{s}{s}", .{
        if (m & 1 != 0) "union_rows+" else "",
        if (m & 2 != 0) "split_slots+" else "",
        if (m & 4 != 0) "wide_loads+" else "",
    }) catch "?";
}

const SubsetStat = struct {
    tally: bit_identity.Bf16Tally = .{},
    taken: u64 = 0,
    declined: u64 = 0,
    served_taken: u64 = 0,
};

test "drrace identity: the race hook's MoE down output and the MoE output it ends equal the current kernel's bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer ma.drrace_override = false;
    defer ma.drrace_ideas = .{};
    // the reference and the cur arm are the current kernel whatever MLX_SERVE_DOWNRED_ROWS_SPLIT says
    ma.downred_rows_split_override = false;
    defer ma.downred_rows_split_override = null;
    ma.override = true;
    defer ma.override = null;
    var prng = std.Random.DefaultPrng.init(0xD0_3ED);
    const rnd = prng.random();
    const used = maskOf(race.ideasUsed());

    const gelu = try actTable(false, s);
    defer _ = mlx.mlx_array_free(gelu);
    const ident = try actTable(true, s);
    defer _ = mlx.mlx_array_free(ident);

    var stats: [8]SubsetStat = @splat(.{});
    var outs = bit_identity.Bf16Tally{};
    var kind_taken: [KINDS.len]u64 = @splat(0);
    var variant_taken: [VARIANTS.len]u64 = @splat(0);
    const MAX_CALLS = 3000;
    var call_i: usize = 0;
    var bank: ?struct { g: ma.Bank, u: ma.Bank, d: ma.Bank, pes: mlx.mlx_array } = null;
    defer if (bank) |b| {
        freeBank(b.g);
        freeBank(b.u);
        freeBank(b.d);
        _ = mlx.mlx_array_free(b.pes);
    };
    while (true) : (call_i += 1) {
        // done once every kind met every variant, and every subset that took a served call and the end-to-end tally hold
        // enough elements
        if (call_i >= KINDS.len * VARIANTS.len) {
            var enough = outs.elements >= bit_identity.MIN_ELEMENTS + bit_identity.MIN_ELEMENTS / 10;
            var m: u4 = 0;
            while (m < 8) : (m += 1) {
                const mm: u3 = @intCast(m);
                if (mm & ~used != 0) continue;
                if (stats[mm].served_taken > 0 and stats[mm].tally.elements < bit_identity.MIN_ELEMENTS + bit_identity.MIN_ELEMENTS / 10) enough = false;
            }
            if (enough) break;
        }
        if (call_i >= MAX_CALLS) return error.TestTooFewComparedElements;
        // fresh banks every 16 calls (each bank is 128 experts, as served)
        if (call_i % 16 == 0) {
            if (bank) |b| {
                freeBank(b.g);
                freeBank(b.u);
                freeBank(b.d);
                _ = mlx.mlx_array_free(b.pes);
                bank = null;
            }
            const g = try randBank(rnd, I, H, s);
            const u = try randBank(rnd, I, H, s);
            const d = try randBank(rnd, H, I, s);
            const pes = try randBf16(rnd, &[_]c_int{E}, 2.0, s);
            try evalAll(&[_]mlx.mlx_array{pes});
            bank = .{ .g = g, .u = u, .d = d, .pes = pes };
        }
        const b = bank.?;
        const ki = call_i % KINDS.len;
        const k = KINDS[ki];
        const vi = (call_i / KINDS.len) % VARIANTS.len;
        const v = VARIANTS[vi];
        const served = k.served and v.pes and !v.shared;
        const p = picksFor(rnd, k);
        const nt: c_int = @intCast(k.nt);
        const topk: c_int = @intCast(k.topk);
        const table = if (call_i % 3 == 2) ident else gelu;
        const x = try randBf16(rnd, &[_]c_int{ nt, H }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const act = try hostAct(rnd, &p);
        defer _ = mlx.mlx_array_free(act);
        const scores = try randBf16(rnd, &[_]c_int{ nt, topk }, 0.3, s);
        defer _ = mlx.mlx_array_free(scores);
        const sdown = try randBf16(rnd, &[_]c_int{ nt, H }, 0.5, s);
        defer _ = mlx.mlx_array_free(sdown);
        const glog = try randBf16(rnd, &[_]c_int{nt}, 3.0, s);
        defer _ = mlx.mlx_array_free(glog);
        const inds = mlx.mlx_array_new_data(&p.idx, &[_]c_int{ nt, topk }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const ks = mlx.mlx_array_new_data(&p.ks, &[_]c_int{nt}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ks);
        const pes: ?mlx.mlx_array = if (v.pes) b.pes else null;
        const shared: ?ma.SharedRows = if (v.shared) .{ .down = sdown, .logit = glog } else null;
        const din = ma.DownredRowsIn{ .s = s, .act = act, .down = b.d, .inds = inds, .ks = ks, .ks_host = p.ks[0..k.nt], .scores = scores, .pes = pes, .shared = shared, .nt = nt, .topk = topk, .inter = I, .hidden = H, .gs = GS, .dt = .bfloat16 };

        ma.drrace_override = false;
        const ref = try ma.downredRowsRun(&din);
        defer _ = mlx.mlx_array_free(ref);
        var m: u4 = 0;
        while (m < 8) : (m += 1) {
            const mm: u3 = @intCast(m);
            if (mm & ~used != 0) continue;
            const t0 = ma.drrace_taken;
            ma.drrace_ideas = ideasOf(mm);
            ma.drrace_override = true;
            const got = try ma.downredRowsRun(&din);
            ma.drrace_override = false;
            defer _ = mlx.mlx_array_free(got);
            if (ma.drrace_taken == t0) {
                stats[mm].declined += 1;
                continue;
            }
            stats[mm].taken += 1;
            if (served) stats[mm].served_taken += 1;
            if (mm == used) {
                kind_taken[ki] += 1;
                variant_taken[vi] += 1;
            }
            try stats[mm].tally.add(got, ref, s);
        }

        // end to end through decodeRowsAct with every idea the version uses, the switch on against off
        const want = (try ma.decodeRowsAct(s, x, b.g, b.u, b.d, null, shared, inds, scores, p.ks[0..k.nt], table, GS, true, pes)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(want);
        ma.drrace_ideas = ideasOf(used);
        ma.drrace_override = true;
        const have = (try ma.decodeRowsAct(s, x, b.g, b.u, b.d, null, shared, inds, scores, p.ks[0..k.nt], table, GS, true, pes)) orelse return error.KernelDeclined;
        ma.drrace_override = false;
        defer _ = mlx.mlx_array_free(have);
        try outs.add(have, want, s);
    }

    var buf: [64]u8 = undefined;
    std.debug.print("\n[drrace] identity calls={d} ideas_used={s}\n", .{ call_i, ideasName(used, &buf) });
    for (KINDS, 0..) |k, i| std.debug.print("[drrace] identity kind={s} full_set_taken={d}\n", .{ k.name, kind_taken[i] });
    for (VARIANTS, 0..) |vr, i| std.debug.print("[drrace] identity variant={s} full_set_taken={d}\n", .{ vr.name, variant_taken[i] });
    var m: u4 = 0;
    while (m < 8) : (m += 1) {
        const mm: u3 = @intCast(m);
        if (mm & ~used != 0) continue;
        const st = stats[mm];
        const separable = st.served_taken > 0;
        std.debug.print("[drrace] identity subset={s} taken={d} served_taken={d} declined={d} elements={d} separable={}\n", .{ ideasName(mm, &buf), st.taken, st.served_taken, st.declined, st.tally.elements, separable });
        if (!separable) continue;
        var label_buf: [96]u8 = undefined;
        try st.tally.expectIdentical(try std.fmt.bufPrint(&label_buf, "drrace down output, ideas {s}", .{ideasName(mm, &buf)}));
    }
    // the full set must take served calls: a hook that declines them compares the current kernel with itself
    if (stats[used].served_taken == 0) return error.TestRaceHookTookNoServedCall;
    try outs.expectIdentical("drrace decodeRowsAct output, every used idea, switch on against off");
}

test "drrace served split: MLX_SERVE_DOWNRED_ROWS_SPLIT on gives the MoE down output and the MoE output of the switch off bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    ma.drrace_override = false;
    defer ma.downred_rows_split_override = null;
    ma.override = true;
    defer ma.override = null;
    var prng = std.Random.DefaultPrng.init(0xD0_3EE);
    const rnd = prng.random();
    const gelu = try actTable(false, s);
    defer _ = mlx.mlx_array_free(gelu);

    var downs = bit_identity.Bf16Tally{};
    var outs = bit_identity.Bf16Tally{};
    const taken0 = ma.downred_rows_split_taken;
    var served_calls: u64 = 0;
    const MAX_CALLS = 3000;
    var call_i: usize = 0;
    var bank: ?struct { g: ma.Bank, u: ma.Bank, d: ma.Bank, pes: mlx.mlx_array } = null;
    defer if (bank) |b| {
        freeBank(b.g);
        freeBank(b.u);
        freeBank(b.d);
        _ = mlx.mlx_array_free(b.pes);
    };
    while (call_i < KINDS.len * VARIANTS.len or
        downs.elements < bit_identity.MIN_ELEMENTS + bit_identity.MIN_ELEMENTS / 10 or
        outs.elements < bit_identity.MIN_ELEMENTS + bit_identity.MIN_ELEMENTS / 10) : (call_i += 1)
    {
        if (call_i >= MAX_CALLS) return error.TestTooFewComparedElements;
        if (call_i % 16 == 0) {
            if (bank) |b| {
                freeBank(b.g);
                freeBank(b.u);
                freeBank(b.d);
                _ = mlx.mlx_array_free(b.pes);
                bank = null;
            }
            const g = try randBank(rnd, I, H, s);
            const u = try randBank(rnd, I, H, s);
            const d = try randBank(rnd, H, I, s);
            const pes = try randBf16(rnd, &[_]c_int{E}, 2.0, s);
            try evalAll(&[_]mlx.mlx_array{pes});
            bank = .{ .g = g, .u = u, .d = d, .pes = pes };
        }
        const b = bank.?;
        const k = KINDS[call_i % KINDS.len];
        const v = VARIANTS[(call_i / KINDS.len) % VARIANTS.len];
        const served = k.served and v.pes and !v.shared;
        const p = picksFor(rnd, k);
        const nt: c_int = @intCast(k.nt);
        const topk: c_int = @intCast(k.topk);
        const x = try randBf16(rnd, &[_]c_int{ nt, H }, 1.0, s);
        defer _ = mlx.mlx_array_free(x);
        const act = try hostAct(rnd, &p);
        defer _ = mlx.mlx_array_free(act);
        const scores = try randBf16(rnd, &[_]c_int{ nt, topk }, 0.3, s);
        defer _ = mlx.mlx_array_free(scores);
        const sdown = try randBf16(rnd, &[_]c_int{ nt, H }, 0.5, s);
        defer _ = mlx.mlx_array_free(sdown);
        const glog = try randBf16(rnd, &[_]c_int{nt}, 3.0, s);
        defer _ = mlx.mlx_array_free(glog);
        const inds = mlx.mlx_array_new_data(&p.idx, &[_]c_int{ nt, topk }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const ks = mlx.mlx_array_new_data(&p.ks, &[_]c_int{nt}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ks);
        const pes: ?mlx.mlx_array = if (v.pes) b.pes else null;
        const shared: ?ma.SharedRows = if (v.shared) .{ .down = sdown, .logit = glog } else null;
        const din = ma.DownredRowsIn{ .s = s, .act = act, .down = b.d, .inds = inds, .ks = ks, .ks_host = p.ks[0..k.nt], .scores = scores, .pes = pes, .shared = shared, .nt = nt, .topk = topk, .inter = I, .hidden = H, .gs = GS, .dt = .bfloat16 };

        ma.downred_rows_split_override = false;
        const ref = try ma.downredRowsRun(&din);
        defer _ = mlx.mlx_array_free(ref);
        const want = (try ma.decodeRowsAct(s, x, b.g, b.u, b.d, null, shared, inds, scores, p.ks[0..k.nt], gelu, GS, true, pes)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(want);
        ma.downred_rows_split_override = true;
        const t0 = ma.downred_rows_split_taken;
        const got = try ma.downredRowsRun(&din);
        defer _ = mlx.mlx_array_free(got);
        const have = (try ma.decodeRowsAct(s, x, b.g, b.u, b.d, null, shared, inds, scores, p.ks[0..k.nt], gelu, GS, true, pes)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(have);
        ma.downred_rows_split_override = false;
        const took = ma.downred_rows_split_taken - t0;
        // a served shape must take the split-slots kernel on both calls
        if (served and took != 2) return error.TestServedSplitDeclined;
        if (served) served_calls += 1;
        // a call the kernel declined compares the current kernel with itself, so only calls it took on both counts are
        // tallied; one taken without the other is a defect of the switch
        if (took == 1) return error.TestServedSplitTookOneOfTwo;
        if (took == 2) {
            try downs.add(got, ref, s);
            try outs.add(have, want, s);
        }
    }
    if (served_calls == 0) return error.TestServedSplitTookNoCall;
    std.debug.print("\n[drrace] served split calls={d} served_calls={d} split_taken={d} down_elements={d} out_elements={d}\n", .{ call_i, served_calls, ma.downred_rows_split_taken - taken0, downs.elements, outs.elements });
    try downs.expectIdentical("drrace served split: MoE down output, switch on against off");
    try outs.expectIdentical("drrace served split: decodeRowsAct output, switch on against off");
}

// ------------------------------------------------------------------------------------------------- timing ubench

const UB = [_]Kind{
    .{ .name = "r2_union13", .nt = 2, .topk = 8, .shared = .{ 0, 3, 0, 0, 0, 0, 0, 0 }, .served = true },
    .{ .name = "r2_union16", .nt = 2, .topk = 8, .served = true },
    .{ .name = "r3_union17", .nt = 3, .topk = 8, .shared = .{ 0, 3, 4, 0, 0, 0, 0, 0 }, .served = true },
};
const NCOPY = 2;
const NTAB = 64;
const WARM = 2;
const BATCHES = 9;
const CALLS_SMALL = 8;
const CALLS_LARGE = 40;
/// Units one marginalUs call builds.
const UNITS_PER_MARGINAL: u64 = (WARM + BATCHES) * (CALLS_SMALL + CALLS_LARGE);

const Form = enum { dr, layer };

/// An arm: the current kernel (null) or the hook with an idea mask.
const Arm = ?u3;

const Bench = struct {
    k: Kind,
    /// [nt, H]: the layer form's input
    x0: mlx.mlx_array,
    /// [nt * topk, I]: the dr form's activations (every slot used)
    act0: mlx.mlx_array,
    scores: mlx.mlx_array,
    inds: [NTAB]mlx.mlx_array,
    ks: [NTAB]mlx.mlx_array,
    picks: [NTAB]Picks,
};

/// The next (table, bank copy): one rotation over every batch, so a short batch does not keep the first ones warm.
var rot: usize = 0;

fn firstElem(a: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_slice(&e, a, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, e, .bfloat16, s));
    return out;
}

/// base + 0 * (the output's first element): the next unit waits on this one.
fn chainNext(base: mlx.mlx_array, y: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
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
    try mlx.check(mlx.mlx_add(&out, base, z, s));
    return out;
}

/// Wall ns of one batch of `calls` dependent units (`arm` absent: the chain ops alone). Only the chain's end is evaluated.
fn batch(b: *const Bench, banks: []const [3]ma.Bank, pes: mlx.mlx_array, table: mlx.mlx_array, arm: ?Arm, form: Form, calls: usize, s: mlx.mlx_stream) !u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = io_util.Stopwatch.init(io);
    const base = if (form == .dr) b.act0 else b.x0;
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&x, base));
    defer _ = mlx.mlx_array_free(x);
    const nt: c_int = @intCast(b.k.nt);
    const topk: c_int = @intCast(b.k.topk);
    for (0..calls) |_| {
        const c = rot;
        rot +%= 1;
        const a = arm orelse {
            const nx = try chainNext(base, x, s);
            _ = mlx.mlx_array_free(x);
            x = nx;
            continue;
        };
        const ti = c % NTAB;
        const bk = banks[(c / NTAB) % banks.len];
        ma.drrace_override = a != null;
        ma.drrace_ideas = if (a) |m| ideasOf(m) else .{};
        defer ma.drrace_override = false;
        const y = switch (form) {
            .dr => blk: {
                const din = ma.DownredRowsIn{ .s = s, .act = x, .down = bk[2], .inds = b.inds[ti], .ks = b.ks[ti], .ks_host = b.picks[ti].ks[0..b.k.nt], .scores = b.scores, .pes = pes, .shared = null, .nt = nt, .topk = topk, .inter = I, .hidden = H, .gs = GS, .dt = .bfloat16 };
                break :blk try ma.downredRowsRun(&din);
            },
            .layer => (try ma.decodeRowsAct(s, x, bk[0], bk[1], bk[2], null, null, b.inds[ti], b.scores, b.picks[ti].ks[0..b.k.nt], table, GS, true, pes)) orelse return error.KernelDeclined,
        };
        defer _ = mlx.mlx_array_free(y);
        const nx = try chainNext(base, y, s);
        _ = mlx.mlx_array_free(x);
        x = nx;
    }
    try evalAll(&[_]mlx.mlx_array{x});
    return sw.read();
}

fn median(b: *const Bench, banks: []const [3]ma.Bank, pes: mlx.mlx_array, table: mlx.mlx_array, arm: ?Arm, form: Form, calls: usize, s: mlx.mlx_stream) !f64 {
    var t: [BATCHES]u64 = undefined;
    for (0..WARM + BATCHES) |i| {
        const v = try batch(b, banks, pes, table, arm, form, calls, s);
        if (i >= WARM) t[i - WARM] = v;
    }
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[BATCHES / 2]);
}

/// Marginal us per unit: the slope between CALLS_SMALL and CALLS_LARGE units, which cancels the fixed eval cost.
fn marginalUs(b: *const Bench, banks: []const [3]ma.Bank, pes: mlx.mlx_array, table: mlx.mlx_array, arm: ?Arm, form: Form, s: mlx.mlx_stream) !f64 {
    const small = try median(b, banks, pes, table, arm, form, CALLS_SMALL, s);
    const large = try median(b, banks, pes, table, arm, form, CALLS_LARGE, s);
    return (large - small) / @as(f64, CALLS_LARGE - CALLS_SMALL) / 1000.0;
}

fn roundsFromEnv() usize {
    if (std.c.getenv("DRRACE_ROUNDS")) |p| {
        const v = std.fmt.parseInt(usize, std.mem.span(p), 10) catch 0;
        if (v >= 1 and v <= 64) return v;
    }
    return 9;
}

fn armName(a: Arm, used: u3) []const u8 {
    const m = a orelse return "cur";
    if (m == used) return "race";
    return switch (m) {
        1 => "race_union_rows",
        2 => "race_split_slots",
        4 => "race_wide_loads",
        else => "race_other",
    };
}

// Records: `[drrace] ideas union_rows= split_slots= wide_loads=` (the version's ideasUsed), `[drrace] shape ...` per
// shape, `[drrace] chain round= shape= form= t0_ms= t1_ms= us=` (the chain ops alone), then one a measured arm,
// `[drrace] rec round= shape= arm= form= t0_ms= t1_ms= us= hook_taken= hook_declined= ok=` (us: the marginal wall us of
// one unit, the chain ops subtracted). ok is false when the cur arm reached the hook or a race arm's hook calls do not add
// up to its units; a race arm with hook_declined above 0 timed the current kernel on those calls. The reader classifies
// each (round, shape) window by the GPU clock state and takes paired per-round differences, each race arm against cur, in
// one state. A record may follow the test runner's progress prefix on its line.
test "drrace ubench: MoE down at 2 and 3 rows, the current kernel against the race hook and each idea alone (DRRACE_UBENCH=1)" {
    const gate = std.c.getenv("DRRACE_UBENCH") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(gate), "1")) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    defer ma.drrace_override = false;
    defer ma.drrace_ideas = .{};
    // the reference and the cur arm are the current kernel whatever MLX_SERVE_DOWNRED_ROWS_SPLIT says
    ma.downred_rows_split_override = false;
    defer ma.downred_rows_split_override = null;
    ma.override = true;
    defer ma.override = null;
    var prng = std.Random.DefaultPrng.init(0xD0_3EBE);
    const rnd = prng.random();
    const rounds = roundsFromEnv();
    const used = maskOf(race.ideasUsed());

    var banks: [NCOPY][3]ma.Bank = undefined;
    var nb: usize = 0;
    defer for (banks[0..nb]) |bk| for (bk) |b| freeBank(b);
    for (0..NCOPY) |c| {
        banks[c] = .{ try randBank(rnd, I, H, s), try randBank(rnd, I, H, s), try randBank(rnd, H, I, s) };
        nb += 1;
    }
    const table = try actTable(false, s);
    defer _ = mlx.mlx_array_free(table);
    const pes = try randBf16(rnd, &[_]c_int{E}, 2.0, s);
    defer _ = mlx.mlx_array_free(pes);
    try evalAll(&[_]mlx.mlx_array{pes});

    var benches: [UB.len]Bench = undefined;
    var built: usize = 0;
    defer for (benches[0..built]) |b| {
        _ = mlx.mlx_array_free(b.x0);
        _ = mlx.mlx_array_free(b.act0);
        _ = mlx.mlx_array_free(b.scores);
        for (b.inds) |a| _ = mlx.mlx_array_free(a);
        for (b.ks) |a| _ = mlx.mlx_array_free(a);
    };
    for (UB, 0..) |k, i| {
        const nt: c_int = @intCast(k.nt);
        const topk: c_int = @intCast(k.topk);
        var bn: Bench = .{ .k = k, .x0 = try randBf16(rnd, &[_]c_int{ nt, H }, 1.0, s), .act0 = try randBf16(rnd, &[_]c_int{ nt * topk, I }, 2.0, s), .scores = try randBf16(rnd, &[_]c_int{ nt, topk }, 0.3, s), .inds = undefined, .ks = undefined, .picks = undefined };
        var usum: usize = 0;
        for (0..NTAB) |t| {
            bn.picks[t] = picksFor(rnd, k);
            usum += bn.picks[t].union_size();
            bn.inds[t] = mlx.mlx_array_new_data(&bn.picks[t].idx, &[_]c_int{ nt, topk }, 2, .uint32);
            bn.ks[t] = mlx.mlx_array_new_data(&bn.picks[t].ks, &[_]c_int{nt}, 1, .uint32);
        }
        try evalAll(&[_]mlx.mlx_array{ bn.x0, bn.act0, bn.scores });
        try evalAll(&bn.inds);
        try evalAll(&bn.ks);
        benches[i] = bn;
        built += 1;
        std.debug.print("[drrace] shape {s} rows={d} topk={d} tables={d} mean_union={d:.2} bank_copies={d}\n", .{ k.name, k.nt, k.topk, NTAB, @as(f64, @floatFromInt(usum)) / NTAB, NCOPY });
    }

    // arms: cur, the full set, and each used idea alone when the version uses two or more
    var arms: [5]Arm = undefined;
    var n_arms: usize = 0;
    arms[n_arms] = null;
    n_arms += 1;
    arms[n_arms] = used;
    n_arms += 1;
    if (@popCount(used) >= 2) {
        for ([_]u3{ 1, 2, 4 }) |one| {
            if (used & one != 0) {
                arms[n_arms] = one;
                n_arms += 1;
            }
        }
    }
    std.debug.print("\n[drrace] ideas union_rows={} split_slots={} wide_loads={}\n", .{ used & 1 != 0, used & 2 != 0, used & 4 != 0 });
    std.debug.print("[drrace] start rounds={d} shapes={d} arms={d} unit=us_marginal_wall\n", .{ rounds, UB.len, n_arms });
    var failed: usize = 0;
    var race_declined_total: u64 = 0;
    for (0..rounds) |round| {
        for (UB, 0..) |k, i| {
            const b = &benches[i];
            for ([_]Form{ .dr, .layer }) |form| {
                const c0 = io_util.nowMs(io);
                const chain = try marginalUs(b, &banks, pes, table, null, form, s);
                const c1 = io_util.nowMs(io);
                std.debug.print("[drrace] chain round={d} shape={s} form={s} t0_ms={d} t1_ms={d} us={d:.3}\n", .{ round, k.name, @tagName(form), c0, c1, chain });
                for (0..n_arms) |j| {
                    const a = arms[if (round % 2 == 0) j else n_arms - 1 - j];
                    const tk0 = ma.drrace_taken;
                    const dc0 = ma.drrace_declined;
                    const t0 = io_util.nowMs(io);
                    const us = try marginalUs(b, &banks, pes, table, a, form, s) - chain;
                    const t1 = io_util.nowMs(io);
                    const tk = ma.drrace_taken - tk0;
                    const dc = ma.drrace_declined - dc0;
                    const ok = if (a == null) tk == 0 and dc == 0 else tk + dc == UNITS_PER_MARGINAL;
                    if (!ok) failed += 1;
                    if (a != null) race_declined_total += dc;
                    std.debug.print("[drrace] rec round={d} shape={s} arm={s} form={s} t0_ms={d} t1_ms={d} us={d:.3} hook_taken={d} hook_declined={d} ok={}\n", .{ round, k.name, armName(a, used), @tagName(form), t0, t1, us, tk, dc, ok });
                }
            }
        }
    }
    std.debug.print("[drrace] done rounds={d} checks_failed={d} race_declined_total={d}\n", .{ rounds, failed, race_declined_total });
    try std.testing.expectEqual(@as(usize, 0), failed);
}
