//! Row-invariance probe, a diagnostic that is off unless MLX_SERVE_ROW_PROBE=1. At the end of a request's prompt it runs
//! the same k tokens twice: as k one-row forwards (plain greedy decode) and as one k-row forward (the shape of a drafter
//! verify). Each arm runs on its own `KVCache.shadowClone` of the live cache, so both start from the live, unshared state
//! the real paths see (same views, same in-place gate), and the live cache is never written; the probe checks that with
//! `sameStateAs` and fails the request if it changed. In each forward it keeps one reference to every op output listed
//! in `Op`, per layer, then compares row r of each k-row output with the r-th one-row forward's output bit for bit and
//! prints where they first part. The head-tail slot, the schedule's count and `topk_active` are put back afterwards.
//!
//! Env: MLX_SERVE_ROW_PROBE=1 turns it on. MLX_SERVE_ROW_PROBE_ROWS=<k> (2 to 8, default 3). MLX_SERVE_ROW_PROBE_COUNT=<n>
//! (0 to 2^32-1) sets the top-k schedule's count before the first row (default: the schedule's n, so every row routes at
//! its second k). An out-of-range or malformed value turns the probe off with one warning. The one-row forward of row i
//! routes at the schedule's k for count n +| i, as plain decode would; the k-row forward routes every row at the k for
//! count n, as the verify does. Every other switch the server reads applies to both arms.
//!
//! Tokens: row 0 is the greedy token after the prompt, row i + 1 the greedy token after the one-row forward of row i.
//! Comparison: every captured array is cast to float32 on the GPU (exact for bf16, f16 and the integer expert ids) and
//! compared bit for bit. Expert ids and weights are compared in the slot order the kernel produced (`expert_ids`,
//! `expert_weights`) and again as sets sorted by id (`expert_ids_sorted`, `expert_weights_sorted`). The verdict leaves out
//! `logits` (at one row they come from the pruned head) and values the forward itself never computed (`probe-evaluated`:
//! the router logits at one row, where the fused router kernel routes without them); those print on their own lines.
const std = @import("std");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const transformer_mod = @import("transformer.zig");
const Transformer = transformer_mod.Transformer;
const ForwardCtx = transformer_mod.ForwardCtx;

pub const MAX_ROWS = 8;

/// The captured op outputs in the order a layer builds them (the first-difference order), with the two derived sorted
/// routing views placed right after the routing they are derived from.
pub const Op = enum {
    attn_in, // the attention input norm (or the previous layer's carried seam norm)
    q_proj,
    k_proj,
    v_proj,
    q_rope, // q after its per-head norm and RoPE, [B, H, S, D]
    k_rope,
    v_rope, // v after its norm, [B, H, S, D] (no RoPE)
    sdpa, // attention output before o_proj, [B, S, H*D]
    o_proj,
    mid, // the residual after the attention seam
    shared, // the dense MLP's output
    router_logits, // at one row the fused router kernel never dispatches these: the probe evaluates the chain's
    expert_ids, // slot order as produced
    expert_weights, // the renormalized weights in the expert dtype, before any per-expert scale, slot order
    expert_ids_sorted, // derived: each row's ids sorted
    expert_weights_sorted, // derived: each row's weights in the order of its sorted ids
    experts, // the routed experts' combined output
    out, // the layer's output
    final_norm,
    logits,
};

/// The layer value of the ops after the last layer (`final_norm`, `logits`).
pub const FINAL_LAYER: u32 = std.math.maxInt(u32);

/// `seq` is the capture's place in the forward, so a lost capture keeps its occurrence number among the kept ones.
const Rec = struct { layer: u32, op: Op, row_axis: u8, arr: mlx.mlx_array, seq: u32 };
/// A capture `keep` could not record (a failed reference or append).
const Lost = struct { layer: u32, op: Op, seq: u32 };
/// More lost captures than a forward has capture sites (about 20 a layer) can only mean every capture failed.
const MAX_LOST = 4096;

/// Which attention kernels a forward's layers took, counted while capturing.
pub const Paths = struct { layers: u32 = 0, qk_fused: u32 = 0, kv_in_place: u32 = 0, sdpa_block: u32 = 0, sdpa_rows: u32 = 0 };

/// True only inside the probe's own forwards; every capture site checks it first and does nothing while it is false.
pub var on: bool = false;
/// The layer the forward is building, set by `forwardMoeWith` while `on`.
pub var layer: u32 = 0;
pub var paths: Paths = .{};
var recs: std.ArrayList(Rec) = .empty;
var seq: u32 = 0;
var lost: [MAX_LOST]Lost = undefined;
var lost_n: usize = 0;
/// Lost captures past `MAX_LOST`; any makes the probe fail.
var lost_overflow: usize = 0;

fn noteLost(op: Op, sq: u32) void {
    if (lost_n < lost.len) {
        lost[lost_n] = .{ .layer = layer, .op = op, .seq = sq };
        lost_n += 1;
    } else lost_overflow += 1;
}

/// Keeps one reference to `arr` for the current layer. `row_axis` is the axis that holds the forward's rows.
pub fn keep(op: Op, row_axis: u8, arr: mlx.mlx_array) void {
    if (!on or arr.ctx == null) return;
    const sq = seq;
    seq += 1;
    var ref = mlx.mlx_array_new();
    if (mlx.mlx_array_set(&ref, arr) != 0) {
        _ = mlx.mlx_array_free(ref);
        noteLost(op, sq);
        return;
    }
    recs.append(std.heap.c_allocator, .{ .layer = layer, .op = op, .row_axis = row_axis, .arr = ref, .seq = sq }) catch {
        _ = mlx.mlx_array_free(ref);
        noteLost(op, sq);
    };
}

/// The capture count, for `mergeRows`.
pub fn mark() usize {
    return recs.items.len;
}

/// A block op run one row at a time (row-exact verify) captures each of its ops once a row: `rows` equal runs since
/// `start`. Joins each op's per-row captures along its row axis into one capture, so the k-row arm keeps one record
/// an op as the block path does. Runs that differ in shape are kept as they are and counted lost (the probe fails).
pub fn mergeRows(start: usize, rows: usize) void {
    if (!on or rows < 2 or rows > MAX_ROWS or start > recs.items.len) return;
    const n = recs.items.len - start;
    if (n == 0) return;
    if (n % rows != 0) {
        noteLost(recs.items[start].op, recs.items[start].seq);
        return;
    }
    const m = n / rows;
    for (0..m) |j| {
        const first = recs.items[start + j];
        for (1..rows) |r| {
            const other = recs.items[start + r * m + j];
            if (other.op != first.op or other.layer != first.layer or other.row_axis != first.row_axis) {
                noteLost(first.op, first.seq);
                return;
            }
        }
    }
    var merged: [64]Rec = undefined;
    if (m > merged.len) {
        noteLost(recs.items[start].op, recs.items[start].seq);
        return;
    }
    for (0..m) |j| {
        var parts: [MAX_ROWS]mlx.mlx_array = undefined;
        for (0..rows) |r| parts[r] = recs.items[start + r * m + j].arr;
        const first = recs.items[start + j];
        const vec = mlx.mlx_vector_array_new_data(&parts, rows);
        defer _ = mlx.mlx_vector_array_free(vec);
        var joined = mlx.mlx_array_new();
        if (mlx.mlx_concatenate_axis(&joined, vec, first.row_axis, mlx.gpuStream()) != 0) {
            _ = mlx.mlx_array_free(joined);
            noteLost(first.op, first.seq);
            joined = .{ .ctx = null };
        }
        merged[j] = .{ .layer = first.layer, .op = first.op, .row_axis = first.row_axis, .arr = joined, .seq = first.seq };
    }
    for (recs.items[start..]) |r| _ = mlx.mlx_array_free(r.arr);
    recs.shrinkRetainingCapacity(start);
    for (merged[0..m]) |r| {
        if (r.arr.ctx == null) continue;
        recs.append(std.heap.c_allocator, r) catch {
            _ = mlx.mlx_array_free(r.arr);
            noteLost(r.op, r.seq);
        };
    }
}

/// The occurrence number of the capture at `sq` among every capture (kept or lost) of its layer and op.
fn occurrence(l: u32, op: Op, sq: u32) usize {
    var n: usize = 0;
    for (recs.items) |r| {
        if (r.layer == l and r.op == op and r.seq < sq) n += 1;
    }
    for (lost[0..lost_n]) |x| {
        if (x.layer == l and x.op == op and x.seq < sq) n += 1;
    }
    return n;
}

/// One attention layer's kernels, counted while capturing.
pub fn notePaths(qk_fused: bool, kv_in_place: bool) void {
    paths.layers += 1;
    if (qk_fused) paths.qk_fused += 1;
    if (kv_in_place) paths.kv_in_place += 1;
}

fn dropRecs() void {
    for (recs.items) |r| _ = mlx.mlx_array_free(r.arr);
    recs.clearRetainingCapacity();
    seq = 0;
    lost_n = 0;
    lost_overflow = 0;
    paths = .{};
}

const Status = enum { ok, empty, no_row_axis, width_mismatch, dropped };

/// The data of a record that holds no values (its status says why); never freed.
var no_values: [0]f32 = .{};

/// One captured array on the host: `rows` rows of `n` float32 values each.
const Host = struct {
    layer: u32,
    op: Op,
    /// Occurrence of this (layer, op) in the forward; a sorted view carries its source record's.
    nth: usize,
    rows: usize,
    n: usize,
    data: []f32,
    /// False when the forward's own eval never computed it (the probe's cast did).
    computed: bool,
    status: Status = .ok,
};

/// One forward's captures on the host.
const Arm = struct {
    hosts: std.ArrayList(Host) = .empty,
    paths: Paths = .{},

    fn deinit(self: *Arm, a: std.mem.Allocator) void {
        for (self.hosts.items) |h| {
            if (h.data.len > 0) a.free(h.data);
        }
        self.hosts.deinit(a);
    }
};

const Cfg = struct { rows: usize, count: ?u32 };

fn parseEnv(name: [*:0]const u8) error{Invalid}!?u64 {
    const raw = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u64, std.mem.sliceTo(raw, 0), 10) catch error.Invalid;
}

/// The probe's settings, read once (any thread); null when it is off or a setting is out of range. The same publish
/// pattern as `Transformer.topKSchedule`: only the thread that moves the state from 0 to 3 writes `v`, then publishes it
/// with a release store, and readers acquire.
fn config() ?Cfg {
    const S = struct {
        var state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on, 3 being written
        var v: Cfg = .{ .rows = 0, .count = null };
    };
    while (true) {
        switch (S.state.load(.acquire)) {
            2 => return S.v,
            1 => return null,
            3 => std.atomic.spinLoopHint(),
            else => {
                if (S.state.cmpxchgStrong(0, 3, .acq_rel, .acquire) != null) continue;
                if (readConfig()) |c| {
                    S.v = c;
                    S.state.store(2, .release);
                    return c;
                }
                S.state.store(1, .release);
                return null;
            },
        }
    }
}

fn readConfig() ?Cfg {
    const raw = std.c.getenv("MLX_SERVE_ROW_PROBE") orelse return null;
    if (!std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")) return null;
    const rows_env = parseEnv("MLX_SERVE_ROW_PROBE_ROWS") catch null;
    const rows = rows_env orelse 3;
    if (rows < 2 or rows > MAX_ROWS or (rows_env == null and std.c.getenv("MLX_SERVE_ROW_PROBE_ROWS") != null)) {
        log.warn("[row-probe] off: MLX_SERVE_ROW_PROBE_ROWS must be 2 to {d}\n", .{MAX_ROWS});
        return null;
    }
    const count_env = parseEnv("MLX_SERVE_ROW_PROBE_COUNT") catch {
        log.warn("[row-probe] off: MLX_SERVE_ROW_PROBE_COUNT is not a number\n", .{});
        return null;
    };
    var count: ?u32 = null;
    if (count_env) |c| {
        count = std.math.cast(u32, c) orelse {
            log.warn("[row-probe] off: MLX_SERVE_ROW_PROBE_COUNT is past the schedule count's range\n", .{});
            return null;
        };
    }
    return .{ .rows = @intCast(rows), .count = count };
}

pub fn requested() bool {
    return config() != null;
}

/// Moves every kept record of the forward just run to the host as `rows` rows, adds the sorted routing views, then
/// frees the records.
fn takeArm(a: std.mem.Allocator, rows: usize, s: mlx.mlx_stream, arm: *Arm) !void {
    defer dropRecs();
    if (lost_overflow > 0) return error.RowProbeTooManyLostCaptures;
    arm.paths = paths;
    // A lost capture stays a record (status `dropped`) at its own occurrence, so it is counted once, as uncompared,
    // and never also as the other arm's one-sided record.
    for (lost[0..lost_n]) |x| {
        try arm.hosts.append(a, .{ .layer = x.layer, .op = x.op, .nth = occurrence(x.layer, x.op, x.seq), .rows = rows, .n = 0, .data = &no_values, .computed = true, .status = .dropped });
    }
    // Whether the forward's own eval computed each record, read for every record before the probe evaluates any cast
    // (an earlier record's cast could otherwise compute a later record's lazy array). The arms run one after the other,
    // so this is each forward's snapshot, taken right after that forward and before the next one runs.
    const ready = try a.alloc(bool, recs.items.len);
    defer a.free(ready);
    for (recs.items, ready) |r, *rd| {
        rd.* = false;
        if (mlx._mlx_array_is_available(rd, r.arr) != 0) return error.RowProbeAvailability;
    }
    for (recs.items, ready) |r, rd| {
        const base: Host = .{ .layer = r.layer, .op = r.op, .nth = occurrence(r.layer, r.op, r.seq), .rows = rows, .n = 0, .data = &no_values, .computed = rd };
        // A fused kernel that writes K/V straight into the cache can leave its k/v outputs empty.
        if (mlx.mlx_array_size(r.arr) == 0) {
            var h = base;
            h.status = .empty;
            try arm.hosts.append(a, h);
            continue;
        }
        // At k rows the row axis must hold exactly `rows` rows. A one-row forward's record is its one row whatever its
        // shape (a fused kernel may hand back a flat [K] or a [1, K]), so it is taken whole.
        const nd = mlx.mlx_array_ndim(r.arr);
        if (rows > 1 and nd <= r.row_axis) {
            var h = base;
            h.status = .no_row_axis;
            try arm.hosts.append(a, h);
            continue;
        }
        if (rows > 1 and @as(usize, @intCast(mlx.getShape(r.arr)[r.row_axis])) != rows) {
            var h = base;
            h.status = .width_mismatch;
            try arm.hosts.append(a, h);
            continue;
        }
        var moved = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(moved);
        if (rows > 1 and r.row_axis != 0) {
            try mlx.check(mlx.mlx_swapaxes(&moved, r.arr, 0, r.row_axis, s));
        } else {
            try mlx.check(mlx.mlx_array_set(&moved, r.arr));
        }
        var f32a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32a);
        try mlx.check(mlx.mlx_astype(&f32a, moved, .float32, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_contiguous(&flat, f32a, false, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        const size = mlx.mlx_array_size(flat);
        if (size % rows != 0) {
            var h = base;
            h.status = .width_mismatch;
            try arm.hosts.append(a, h);
            continue;
        }
        const ptr = mlx.mlx_array_data_float32(flat) orelse return error.RowProbeNoData;
        const data = try a.dupe(f32, ptr[0..size]);
        errdefer a.free(data);
        var h = base;
        h.n = size / rows;
        h.data = data;
        try arm.hosts.append(a, h);
    }
    try addSorted(a, arm);
}

/// Appends, for every layer's expert ids, a copy with each row sorted by id and the weights carried along. The ids'
/// k-th occurrence in a layer pairs with the weights' k-th occurrence in the same layer, and only when both hold values
/// of the same width; each view keeps its source record's occurrence number, and the sorted weights count as computed
/// only when both their sources were.
fn addSorted(a: std.mem.Allocator, arm: *Arm) !void {
    const n0 = arm.hosts.items.len;
    for (0..n0) |i| {
        const ids = arm.hosts.items[i];
        if (ids.op != .expert_ids or ids.status != .ok) continue;
        var w: ?Host = null;
        if (findNth(arm.hosts.items[0..n0], ids.layer, .expert_weights, ids.nth)) |wh| {
            if (wh.status == .ok and wh.n == ids.n) w = wh.*;
        }
        const sid = try a.dupe(f32, ids.data);
        const sw: ?[]f32 = if (w) |wh| (a.dupe(f32, wh.data) catch |e| {
            a.free(sid);
            return e;
        }) else null;
        for (0..ids.rows) |r| sortPairs(sid[r * ids.n ..][0..ids.n], if (sw) |x| x[r * ids.n ..][0..ids.n] else null);
        var hi = ids;
        hi.op = .expert_ids_sorted;
        hi.data = sid;
        arm.hosts.append(a, hi) catch |e| {
            a.free(sid);
            if (sw) |x| a.free(x);
            return e;
        };
        if (sw) |x| {
            var hw = w.?;
            hw.op = .expert_weights_sorted;
            hw.data = x;
            hw.computed = ids.computed and w.?.computed;
            arm.hosts.append(a, hw) catch |e| {
                a.free(x);
                return e;
            };
        }
    }
}

/// Insertion sort of `ids` (k is at most a few dozen), carrying `ws` along.
fn sortPairs(ids: []f32, ws: ?[]f32) void {
    var i: usize = 1;
    while (i < ids.len) : (i += 1) {
        var j = i;
        while (j > 0 and ids[j - 1] > ids[j]) : (j -= 1) {
            std.mem.swap(f32, &ids[j - 1], &ids[j]);
            if (ws) |w| std.mem.swap(f32, &w[j - 1], &w[j]);
        }
    }
}

const Diff = struct { count: usize, max_abs: f64 };

/// Bitwise comparison of two rows of float32 values.
fn diffRow(a: []const f32, b: []const f32) Diff {
    var d: Diff = .{ .count = 0, .max_abs = 0 };
    for (a, b) |x, y| {
        if (@as(u32, @bitCast(x)) == @as(u32, @bitCast(y))) continue;
        d.count += 1;
        const ad = @abs(@as(f64, x) - @as(f64, y));
        if (ad > d.max_abs or std.math.isNan(ad)) d.max_abs = ad;
    }
    return d;
}

/// The record of `op` in layer `l` with occurrence number `nth` (a capture site hit twice in one layer counts per hit).
fn findNth(hs: []const Host, l: u32, op: Op, nth: usize) ?*const Host {
    for (hs) |*h| {
        if (h.layer == l and h.op == op and h.nth == nth) return h;
    }
    return null;
}

/// A record's place in the forward: its layer, its op (the enum is in build order), its occurrence in that layer.
const Where = struct { layer: u32, op: Op, nth: usize };

fn earlier(a: Where, b: Where) bool {
    if (a.layer != b.layer) return a.layer < b.layer;
    if (a.op != b.op) return @intFromEnum(a.op) < @intFromEnum(b.op);
    return a.nth < b.nth;
}

fn noteFirst(slot: *?Where, w: Where) void {
    if (slot.* == null or earlier(w, slot.*.?)) slot.* = w;
}

fn layerName(l: u32, buf: []u8) []const u8 {
    if (l == FINAL_LAYER) return "final";
    return std.fmt.bufPrint(buf, "{d}", .{l}) catch "?";
}

fn lastRowArgmax(logits: mlx.mlx_array, s: mlx.mlx_stream) !i32 {
    const sh = mlx.getShape(logits);
    if (sh.len != 3) return error.RowProbeLogitsShape;
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_slice(&row, logits, &.{ 0, sh[1] - 1, 0 }, 3, &.{ 1, sh[1], sh[2] }, 3, &.{ 1, 1, 1 }, 3, s));
    var am = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(am);
    try mlx.check(mlx.mlx_argmax_axis(&am, row, 2, false, s));
    var ami = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ami);
    try mlx.check(mlx.mlx_astype(&ami, am, .int32, s));
    try mlx.check(mlx.mlx_array_eval(ami));
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&v, ami));
    return v;
}

/// Experts per token the forward just run routed to: the schedule's k when it set one, else the config's.
fn effectiveK(xfm: *const Transformer) u32 {
    return if (xfm.topk_active != 0) xfm.topk_active else @intCast(xfm.config.num_experts_per_tok);
}

/// One forward of `ids` with capture on; returns the logits, evaluated. The caller frees the records on every path.
fn probeForward(xfm: *Transformer, ctx: *ForwardCtx, ids: []const i32) !mlx.mlx_array {
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const input = mlx.mlx_array_new_data(@ptrCast(ids.ptr), &shape, 2, .int32);
    defer _ = mlx.mlx_array_free(input);
    on = true;
    layer = 0;
    defer on = false;
    // The probe's k-row forward stands for a drafter verify (one-row forwards never take the row-exact paths).
    transformer_mod.row_exact_verify = true;
    // Only the k-row forward stands for the verify: the one-row references run with decode's own switch state.
    transformer_mod.row_exact_verify_moe = xfm.config.isMoe() and ids.len >= 2;
    const out_r = xfm.forwardWith(ctx, input);
    transformer_mod.row_exact_verify = false;
    transformer_mod.row_exact_verify_moe = false;
    const out = try out_r;
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// The head settings plain greedy decode runs its forwards with after its first draw (`Generator.sampleLazy`).
pub const Head = struct { want: bool, answer: bool };

/// Runs the probe at the prompt's end (`Generator.initWithOptions`, after the prompt's last forward produced
/// `first_logits`) and prints its report. Never writes the live cache; an error means the request should fail.
pub fn run(a: std.mem.Allocator, xfm: *Transformer, ctx: *ForwardCtx, first_logits: mlx.mlx_array, head: Head) !void {
    const cfg = config() orelse return;
    // The probe stands for a drafting request whose verify has cfg's rows: its forwards take the decode lanes as that
    // request's would (on for a verify of 1 to 3 rows, generate.zig lanesRequest).
    const lanes_saved = ctx.decode_lanes;
    ctx.decode_lanes = cfg.rows >= 1 and cfg.rows <= 3 and transformer_mod.decodeLanesSwitch(xfm.config.isMoe());
    defer ctx.decode_lanes = lanes_saved;
    if (xfm.moe_layers == null) {
        log.info("[row-probe] skipped: the probe captures the MoE trunk only\n", .{});
        return;
    }
    defer dropRecs();
    const s = xfm.s;
    const k = cfg.rows;
    const sch = Transformer.topKSchedule();
    const n0: u32 = cfg.count orelse (if (sch) |v| v.n else 0);
    try mlx.check(mlx.mlx_array_eval(first_logits));

    var ref = try ctx.cache.shadowClone();
    defer ref.deinit();
    const slot = try Transformer.headTailSlotRef();
    defer Transformer.headTailSlotPut(slot);
    const df_snap = xfm.decode_forwards;
    const ta_snap = xfm.topk_active;
    const quiet_snap = Transformer.topk_verify_advance_quiet;
    Transformer.topk_verify_advance_quiet = true;
    defer {
        xfm.decode_forwards = df_snap;
        xfm.topk_active = ta_snap;
        Transformer.topk_verify_advance_quiet = quiet_snap;
    }

    // Both arms run this same token list, so row invariance does not depend on it being plain greedy's trajectory (the
    // argmax here skips the suppression mask the sampler applies); any fixed tokens would do.
    var tokens: [MAX_ROWS + 1]i32 = undefined;
    tokens[0] = try lastRowArgmax(first_logits, s);
    var k_one: [MAX_ROWS]u32 = undefined;

    // Arm 1: k one-row forwards on a shadow of the live cache, greedy, with the head settings and the saturating
    // schedule count plain decode uses.
    var one: [MAX_ROWS]Arm = @splat(.{});
    defer for (&one) |*arm| arm.deinit(a);
    {
        var shadow = try ctx.cache.shadowClone();
        defer shadow.deinit();
        var pos: usize = ctx.moe_seq_offset.*;
        var sctx = ctx.*;
        sctx.cache = &shadow;
        sctx.moe_seq_offset = &pos;
        sctx.head_tail_want = head.want;
        sctx.head_tail_answer = head.answer;
        for (0..k) |i| {
            xfm.decode_forwards = n0 +| @as(u32, @intCast(i));
            const out = try probeForward(xfm, &sctx, tokens[i .. i + 1]);
            defer _ = mlx.mlx_array_free(out);
            k_one[i] = effectiveK(xfm);
            try takeArm(a, 1, s, &one[i]);
            tokens[i + 1] = try lastRowArgmax(out, s);
        }
    }

    // Arm 2: one k-row forward on a fresh shadow of the same live cache, set up as the drafter's verify sets it.
    xfm.decode_forwards = n0;
    var krow: Arm = .{};
    defer krow.deinit(a);
    var k_verify: u32 = 0;
    {
        var shadow = try ctx.cache.shadowClone();
        defer shadow.deinit();
        var pos: usize = ctx.moe_seq_offset.*;
        var hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden);
        var hidden_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden_all);
        var sctx = ctx.*;
        sctx.cache = &shadow;
        sctx.moe_seq_offset = &pos;
        sctx.head_tail_want = head.want;
        sctx.head_tail_answer = head.answer;
        sctx.capture_hidden = &hidden;
        sctx.capture_hidden_all = &hidden_all;
        sctx.drafter_verify_on_moe = xfm.config.isMoe();
        const out = try probeForward(xfm, &sctx, tokens[0..k]);
        defer _ = mlx.mlx_array_free(out);
        k_verify = effectiveK(xfm);
        try takeArm(a, k, s, &krow);
    }
    if (!ctx.cache.sameStateAs(&ref)) {
        log.warn("[row-probe] the live KV cache changed under the probe; failing the request\n", .{});
        return error.RowProbeCacheChanged;
    }
    report(k, n0, tokens[0..k], k_one[0..k], k_verify, one[0..k], &krow);
}

fn report(k: usize, n0: u32, tokens: []const i32, k_one: []const u32, k_verify: u32, one: []const Arm, krow: *const Arm) void {
    var lb: [16]u8 = undefined;
    log.info("[row-probe] rows={d} tokens={any} experts per token one-row={any} k-row={d} count={d}\n", .{ k, tokens, k_one, k_verify, n0 });
    for (one, 0..) |arm, r| {
        const p = arm.paths;
        log.info("[row-probe] paths one-row row={d}: layers={d} qk_fused={d} kv_in_place={d} sdpa_block={d} sdpa_rows={d}\n", .{ r, p.layers, p.qk_fused, p.kv_in_place, p.sdpa_block, p.sdpa_rows });
    }
    const kp = krow.paths;
    log.info("[row-probe] paths k-row: layers={d} qk_fused={d} kv_in_place={d} sdpa_block={d} sdpa_rows={d}\n", .{ kp.layers, kp.qk_fused, kp.kv_in_place, kp.sdpa_block, kp.sdpa_rows });
    for (k_one, 0..) |kk, i| {
        if (kk != k_verify) log.info("[row-probe] note: row {d} routes to {d} experts at one row and {d} in the k-row forward, so its experts differ by design\n", .{ i, kk, k_verify });
    }

    // A difference of any kind counts against the verdict unless its record is excluded (logits, probe-evaluated): the
    // exclusion is decided first. Only a compared record whose bits differ can be a first difference; a record that
    // could not be compared (one-sided, a status or width mismatch, a dropped capture) makes its row incomplete.
    var diffs: usize = 0;
    var firsts: [MAX_ROWS]?Where = @splat(null);
    var uncompared: [MAX_ROWS]usize = @splat(0);
    // Excluded records that differed or were one-sided.
    var excluded_diffs: usize = 0;
    const ks = krow.hosts.items;
    for (ks) |*h| {
        const w: Where = .{ .layer = h.layer, .op = h.op, .nth = h.nth };
        const ln = layerName(h.layer, &lb);
        const op = @tagName(h.op);
        for (0..k) |r| {
            const o_opt = findNth(one[r].hosts.items, h.layer, h.op, w.nth);
            const excluded = h.op == .logits or !h.computed or (if (o_opt) |o| !o.computed else false);
            const tag: []const u8 = if (!excluded) "DIFF" else if (h.op == .logits) "excluded from the verdict (logits)" else "excluded from the verdict (probe-evaluated)";
            var differs = false;
            var compared = true;
            if (o_opt) |o| {
                if (h.status != .ok or o.status != .ok) {
                    // Both kernels wrote K/V in place: nothing to compare, and nothing differs.
                    if (!(h.status == .empty and o.status == .empty)) {
                        differs = true;
                        compared = false;
                        log.info("[row-probe] {s} layer={s} op={s} row={d}: k-row {s}, one-row {s}\n", .{ tag, ln, op, r, @tagName(h.status), @tagName(o.status) });
                    }
                } else if (o.n != h.n) {
                    differs = true;
                    compared = false;
                    log.info("[row-probe] {s} layer={s} op={s} row={d}: {d} values at one row, {d} per row at k rows\n", .{ tag, ln, op, r, o.n, h.n });
                } else {
                    const d = diffRow(h.data[r * h.n ..][0..h.n], o.data);
                    if (d.count > 0) {
                        differs = true;
                        log.info("[row-probe] {s} layer={s} op={s} row={d} differ={d}/{d} maxabs={d}\n", .{ tag, ln, op, r, d.count, h.n, d.max_abs });
                    }
                }
            } else {
                differs = true;
                compared = false;
                log.info("[row-probe] {s} layer={s} op={s} row={d}: only in the k-row forward\n", .{ tag, ln, op, r });
            }
            if (differs and excluded) excluded_diffs += 1;
            if (differs and !excluded) {
                diffs += 1;
                if (compared) {
                    noteFirst(&firsts[r], w);
                } else {
                    uncompared[r] += 1;
                }
            }
        }
    }
    // Records a one-row forward kept that the k-row forward did not: uncompared, so they make the row incomplete.
    for (one, 0..) |arm, r| {
        for (arm.hosts.items) |h| {
            if (findNth(ks, h.layer, h.op, h.nth) != null) continue;
            const excluded = h.op == .logits or !h.computed;
            const tag: []const u8 = if (!excluded) "DIFF" else if (h.op == .logits) "excluded from the verdict (logits)" else "excluded from the verdict (probe-evaluated)";
            log.info("[row-probe] {s} layer={s} op={s} row={d}: only in the one-row forward\n", .{ tag, layerName(h.layer, &lb), @tagName(h.op), r });
            if (excluded) {
                excluded_diffs += 1;
                continue;
            }
            diffs += 1;
            uncompared[r] += 1;
        }
    }

    if (diffs == 0) {
        log.info("[row-probe] no difference in the verdict records ({d} rows); {d} excluded records differed or were one-sided\n", .{ k, excluded_diffs });
        return;
    }
    var overall: ?Where = null;
    var overall_row: usize = 0;
    for (firsts[0..k], 0..) |fr, r| {
        const fw = fr orelse {
            if (uncompared[r] > 0) {
                log.info("[row-probe] row={d} incomplete ({d} records not compared)\n", .{ r, uncompared[r] });
            } else {
                log.info("[row-probe] row={d} matches\n", .{r});
            }
            continue;
        };
        log.info("[row-probe] row={d} first difference: layer={s} op={s} occurrence={d} ({d} records not compared)\n", .{ r, layerName(fw.layer, &lb), @tagName(fw.op), fw.nth, uncompared[r] });
        if (overall == null or earlier(fw, overall.?)) {
            overall = fw;
            overall_row = r;
        }
    }
    const f = overall orelse {
        log.info("[row-probe] no value difference among the compared records, but the comparison is incomplete ({d} records not compared)\n", .{diffs});
        return;
    };
    var not_compared: usize = 0;
    for (uncompared[0..k]) |u| not_compared += u;
    log.info("[row-probe] first difference: layer={s} op={s} occurrence={d} row={d} ({d} value differences, {d} records not compared; {d} excluded records differed or were one-sided)\n", .{ layerName(f.layer, &lb), @tagName(f.op), f.nth, overall_row, diffs - not_compared, not_compared, excluded_diffs });
    const kid = findNth(ks, f.layer, .expert_ids_sorted, f.nth) orelse return;
    for (0..k) |r| {
        const oid = findNth(one[r].hosts.items, f.layer, .expert_ids_sorted, f.nth) orelse continue;
        if (oid.n != kid.n) continue;
        const kr = kid.data[r * kid.n ..][0..kid.n];
        const same = diffRow(kr, oid.data).count == 0;
        log.info("[row-probe] layer={s} row={d} expert set {s}: one-row={any} k-row={any}\n", .{ layerName(f.layer, &lb), r, if (same) "same" else "DIFFERS", oid.data, kr });
    }
}

test "row probe: routing pairs sort by id and carry their weights" {
    var ids = [_]f32{ 7, 2, 5 };
    var ws = [_]f32{ 0.7, 0.2, 0.5 };
    sortPairs(ids[0..], ws[0..]);
    try std.testing.expectEqualSlices(f32, &.{ 2, 5, 7 }, &ids);
    try std.testing.expectEqualSlices(f32, &.{ 0.2, 0.5, 0.7 }, &ws);
}

test "row probe: rows compare bit for bit" {
    const a = [_]f32{ 1.0, -0.0, 3.0 };
    const b = [_]f32{ 1.0, 0.0, 3.5 };
    const d = diffRow(&a, &b);
    try std.testing.expectEqual(@as(usize, 2), d.count);
    try std.testing.expectEqual(@as(f64, 0.5), d.max_abs);
    try std.testing.expectEqual(@as(usize, 0), diffRow(&a, &a).count);
}

test "row probe: a capture site hit twice in a layer matches by occurrence" {
    const e: []f32 = &no_values;
    const hs = [_]Host{
        .{ .layer = 0, .op = .q_proj, .nth = 0, .rows = 1, .n = 0, .data = e, .computed = true },
        .{ .layer = 0, .op = .k_proj, .nth = 0, .rows = 1, .n = 0, .data = e, .computed = true },
        // occurrence 1 was lost: occurrence 2 keeps its own number
        .{ .layer = 0, .op = .q_proj, .nth = 2, .rows = 1, .n = 0, .data = e, .computed = true },
    };
    try std.testing.expectEqual(@as(?*const Host, &hs[2]), findNth(&hs, 0, .q_proj, 2));
    try std.testing.expectEqual(@as(?*const Host, null), findNth(&hs, 0, .q_proj, 1));
}

test "row probe: the first difference orders by layer, then op in build order, then occurrence" {
    try std.testing.expect(earlier(.{ .layer = 2, .op = .out, .nth = 0 }, .{ .layer = 3, .op = .attn_in, .nth = 0 }));
    try std.testing.expect(earlier(.{ .layer = 3, .op = .q_proj, .nth = 0 }, .{ .layer = 3, .op = .k_proj, .nth = 0 }));
    try std.testing.expect(earlier(.{ .layer = 3, .op = .expert_ids_sorted, .nth = 0 }, .{ .layer = 3, .op = .experts, .nth = 0 }));
    try std.testing.expect(earlier(.{ .layer = 39, .op = .out, .nth = 0 }, .{ .layer = FINAL_LAYER, .op = .final_norm, .nth = 0 }));
    var slot: ?Where = null;
    noteFirst(&slot, .{ .layer = 5, .op = .mid, .nth = 0 });
    noteFirst(&slot, .{ .layer = 4, .op = .out, .nth = 0 });
    noteFirst(&slot, .{ .layer = 4, .op = .sdpa, .nth = 1 });
    try std.testing.expectEqual(@as(u32, 4), slot.?.layer);
    try std.testing.expectEqual(Op.sdpa, slot.?.op);
    // Same layer and op: the lower occurrence wins, whichever arrives first.
    var occ: ?Where = null;
    noteFirst(&occ, .{ .layer = 7, .op = .q_proj, .nth = 2 });
    noteFirst(&occ, .{ .layer = 7, .op = .q_proj, .nth = 1 });
    noteFirst(&occ, .{ .layer = 7, .op = .q_proj, .nth = 3 });
    try std.testing.expectEqual(@as(usize, 1), occ.?.nth);
    try std.testing.expect(!earlier(.{ .layer = 7, .op = .q_proj, .nth = 1 }, .{ .layer = 7, .op = .q_proj, .nth = 0 }));
}

test "row probe: capture is a no-op while the probe is off" {
    try std.testing.expect(!on);
    keep(.q_proj, 1, .{ .ctx = null });
    try std.testing.expectEqual(@as(usize, 0), recs.items.len);
}
