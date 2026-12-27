//! A cheaper greedy pick for the drafter's tied 4-bit head, on by default (LESTO_DRAFTER_LOW_RANK_HEAD=0: off). The drafter's state is
//! projected on 320 directions and scored against every row's 4-bit image there, the 256 best rows are scored again with the
//! served 4-bit rows, and the best of those is the draft. The target's verify still picks every committed token, so a
//! missed row can only cost an accepted draft, never change a reply. Only the kernel handles persist between calls.
//!
//! The low-rank pass and the gather both accumulate in float and round once to bf16, since the ties after that rounding
//! matter to the final token.

const std = @import("std");
const mlx = @import("mlx.zig");
const Array = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Name = [*:0]const u8;

/// The drafter's width, the directions kept, and the rows scored again with the served head.
pub const HIDDEN: c_int = 1024;
pub const DIRECTIONS: c_int = 320;
pub const RESCORED: c_int = 256;
/// The merge takes 256 candidates from each block of 8,192 rows and reads at most 8,192 of them.
pub const MIN_ROWS: c_int = 8192;
pub const MAX_ROWS: c_int = 32 * 8192;

/// A 4-bit affine matrix, group 64, borrowed: `w` uint32 [rows, cols / 8], `sc` and `bi` bf16 [rows, cols / 64].
pub const Bank = struct { w: Array, sc: Array, bi: Array };

/// The projection and the head's rows projected with it, owned.
pub const Head = struct {
    /// bf16 [HIDDEN, DIRECTIONS].
    projection: Array,
    /// 4-bit [rows, DIRECTIONS].
    low: Bank,
    rows: c_int,

    pub fn deinit(self: *Head) void {
        for ([_]Array{ self.projection, self.low.w, self.low.sc, self.low.bi }) |a| _ = mlx.mlx_array_free(a);
    }
};

pub fn rowsServed(rows: c_int) bool {
    return rows >= MIN_ROWS and rows <= MAX_ROWS;
}

/// The matrix built into the binary: bf16, little endian, row by row, [HIDDEN, DIRECTIONS]. How it was made: docs/drafter-low-rank-head.md.
const BUILT_IN align(16) = @embedFile("drafter_low_rank_projection.bin").*;
pub const BUILT_IN_SHA256 = "3ba057c313e61e71af939a0dbfc633eaff750efadb7cad5948cb0d7382fdea48";
comptime {
    if (BUILT_IN.len != HIDDEN * DIRECTIONS * 2) @compileError("drafter_low_rank_projection.bin is not bf16 [HIDDEN, DIRECTIONS]");
}

pub fn builtInBytes() []const u8 {
    return &BUILT_IN;
}

/// Where the projection comes from.
pub const Source = union(enum) {
    off,
    built_in,
    file: [*:0]const u8,

    pub fn name(self: Source) []const u8 {
        return switch (self) {
            .off => "0",
            .built_in => "1",
            .file => |path| std.mem.span(path),
        };
    }
};

/// What an unset LESTO_DRAFTER_LOW_RANK_HEAD means.
pub const WHEN_UNSET: Source = .built_in;

/// Unset or 1 is the built-in matrix, 0 or an empty value off, anything else a file's path.
pub fn sourceFrom(value: ?[*:0]const u8) Source {
    const v = value orelse return WHEN_UNSET;
    const text = std.mem.span(v);
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return .off;
    if (std.mem.eql(u8, text, "1")) return .built_in;
    return .{ .file = v };
}

/// The projection of `source`, evaluated; null with `why` set when there is none to use.
pub fn projectionOf(source: Source, why: *[]const u8) ?Array {
    switch (source) {
        .off => {
            why.* = "it is switched off";
            return null;
        },
        .built_in => {
            // MLX copies the bytes, so the array does not depend on the binary's pages.
            const p = mlx.mlx_array_new_data(&BUILT_IN, &.{ HIDDEN, DIRECTIONS }, 2, .bfloat16);
            if (p.ctx != null) return p;
            why.* = "the built-in matrix could not be loaded";
            return null;
        },
        .file => |path| return loadProjection(path, why),
    }
}

/// The projection in `path` (a safetensors file whose tensor `projection` is bf16 [HIDDEN, DIRECTIONS]), evaluated. Null,
/// with `why` set, when the file is missing, unreadable or another shape: the caller then keeps the plain head. An MLX error
/// raised here never outlives the call.
pub fn loadProjection(path: [*:0]const u8, why: *[]const u8) ?Array {
    if (std.c.access(path, 0) != 0) {
        why.* = "the file is missing";
        return null;
    }
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    return loadProjectionTensor(path) catch |err| {
        why.* = switch (err) {
            error.ProjectionShape => "its `projection` tensor is not bf16 [1024, 320]",
            else => "it is not a safetensors file with a `projection` tensor",
        };
        return null;
    };
}

fn loadProjectionTensor(path: [*:0]const u8) !Array {
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_load_safetensors(&map, &meta, path, cpu));
    var p = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(p);
    if (mlx.mlx_map_string_to_array_get(&p, map, "projection") != 0) return error.ProjectionMissing;
    const sh = mlx.getShape(p);
    if (sh.len != 2 or sh[0] != HIDDEN or sh[1] != DIRECTIONS or mlx.mlx_array_dtype(p) != .bfloat16) return error.ProjectionShape;
    try mlx.check(mlx.mlx_array_eval(p));
    return p;
}

// A word contains eight weights. Leave each nibble in place in its half-word:
// scaling the input by powers of two once saves shifts on every row. The bias
// contribution only needs the sum of the eight original input values.
const dot_header =
    \\struct LRInput {
    \\  float4 lo, hi;
    \\  float sum;
    \\};
    \\
    \\template <typename Ptr>
    \\inline LRInput lr_input(Ptr v, uint i) {
    \\  float4 a = float4(float(v[i]), float(v[i+1]), float(v[i+2]), float(v[i+3]));
    \\  float4 b = float4(float(v[i+4]), float(v[i+5]), float(v[i+6]), float(v[i+7]));
    \\  float4 s = a + b;
    \\  float4 factor(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
    \\  return {a * factor, b * factor, (s.x + s.y) + (s.z + s.w)};
    \\}
    \\
    \\inline float lr_dot(LRInput x, uint word, float scale, float bias) {
    \\  ushort2 halves = as_type<ushort2>(word);
    \\  ushort4 mask(15, 240, 3840, 61440);
    \\  float4 a = float4(ushort4(halves.x) & mask);
    \\  float4 b = float4(ushort4(halves.y) & mask);
    \\  return scale * (dot(x.lo, a) + dot(x.hi, b)) + bias * x.sum;
    \\}
    \\
;

// A SIMD group reads four rows, a word per lane per row. Each row's fifth 64-value group is read in the same load, eight
// lanes a row, rather than leaving 24 lanes idle on each row.
const score_source =
    \\constexpr uint rows = 4;
    \\constexpr uint words = 40;
    \\constexpr uint groups = 5;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tile = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    \\const uint first = tile * rows;
    \\if (first >= uint(N)) return;
    \\// Shift the last tile back so even its unused lanes load valid data.
    \\const uint base = min(first, uint(N) - rows);
    \\const uint param = base * groups + min(lane, rows * groups - 1u);
    \\const float scale = float(sc[param]);
    \\const float bias = float(bi[param]);
    \\const LRInput v = lr_input(z, lane * 8u);
    \\const uint quarter = lane / 8u;
    \\const uint t = lane % 8u;
    \\const ushort fifth = ushort(quarter * groups + 4u);
    \\const float extra = lr_dot(lr_input(z, 256u + 8u * t), w[(base + quarter) * words + 32u + t],
    \\                           simd_shuffle(scale, fifth), simd_shuffle(bias, fifth));
    \\// Lane r saves the sum for row r. Store the whole tile together.
    \\float score = 0.0f;
    \\#pragma unroll
    \\for (uint r = 0; r < rows; ++r) {
    \\  const ushort p = ushort(r * groups + quarter);
    \\  float val = lr_dot(v, w[(base + r) * words + lane],
    \\                     simd_shuffle(scale, p), simd_shuffle(bias, p));
    \\  if (quarter == r) val += extra;
    \\  float sum = simd_sum(val);
    \\  if (lane == r) score = sum;
    \\}
    \\if (lane < rows && base + lane >= first) out[base + lane] = T(score);
;

// Turn a bf16 number (expanded exactly to float) into an unsigned sort key.
// Larger keys win. Both zeros get one key and even minus infinity beats padding.
const key_header =
    \\inline uint lr_key(float x) {
    \\  uint bits = as_type<uint>(x) >> 16;
    \\  if (bits == 0x8000u) bits = 0u;
    \\  return bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
    \\}
    \\
;

// Every 8192 scores produce 256 candidates. A discarded row already has
// 256 rows ahead of it in its own block, so it cannot win globally. The
// largest head has 32 blocks: the same kernel can select from their union.
//
// A candidate packs the key above the offset within its block. In both
// passes keep rows with equal keys in input order, including at the cutoff.
const block_header = key_header ++
    \\template <typename Score>
    \\inline uint lr_score_key(Score x) { return lr_key(float(x)); }
    \\
;
const merge_header =
    \\inline uint lr_score_key(uint item) { return item >> 16; }
    \\
;

const select_source =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint tid = sg * 32u + lane;
    \\const uint block = threadgroup_position_in_grid.x;
    \\const uint start = tid * 8u;
    \\threadgroup uint shared_sums[32];
    \\threadgroup atomic_uint hist[4 * 256];
    \\threadgroup uint found[3];
    \\threadgroup uint kept[256];
    \\
    \\uint keys[8];
    \\uint high = 0;
    \\#pragma unroll
    \\for (uint j = 0; j < 8; ++j) {
    \\  uint i = block * 8192u + start + j;
    \\  uint key = i < uint(N) ? lr_score_key(src[i]) : 0u;
    \\  keys[j] = key;
    \\  high = max(high, key);
    \\}
    \\high = simd_max(high);
    \\if (lane == 0) shared_sums[sg] = high;
    \\if (tid < 3) found[tid] = 0xffffffffu;
    \\atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\high = simd_max(shared_sums[lane]);
    \\
    \\// Usually the top 256 scores lie within 256 bf16 steps of the
    \\// maximum. Count only those keys first. If that window was too
    \\// small, select by the high byte and then the low byte of the
    \\// distance from the maximum. No distribution assumption is needed.
    \\uint skip = 0;
    \\uint need = 256;
    \\uint cutoff = 0;
    \\for (uint pass = 0; pass < 3; ++pass) {
    \\  if (pass != 0) {
    \\    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  // Four copies reduce contention on popular bins.
    \\  uint copy_base = (sg % 4u) * 256u;
    \\  uint shift = pass == 1 ? 8u : 0u;
    \\  #pragma unroll
    \\  for (uint j = 0; j < 8; ++j) {
    \\    uint bin = (high - keys[j] - skip) >> shift;
    \\    if (bin < 256u)
    \\      atomic_fetch_add_explicit(&hist[copy_base + bin], 1u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\  // Scan bins in order, first within each SIMD group, then across
    \\  // the eight partial sums. The bin containing the requested rank
    \\  // records its number and how many entries precede it.
    \\  uint n = 0, before = 0;
    \\  if (tid < 256) {
    \\    for (uint h = 0; h < 4; ++h)
    \\      n += atomic_load_explicit(&hist[h * 256u + tid], memory_order_relaxed);
    \\    before = simd_prefix_exclusive_sum(n);
    \\    uint subtotal = simd_sum(n);
    \\    if (lane == 0) shared_sums[sg] = subtotal;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid < 256) {
    \\    uint prefix = simd_prefix_exclusive_sum(lane < 8 ? shared_sums[lane] : 0u);
    \\    before += simd_shuffle(prefix, ushort(sg));
    \\    if (before < need && need <= before + n) found[pass] = (before << 16) | tid;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  uint hit = found[pass];
    \\  if (hit == 0xffffffffu) continue;
    \\  skip += (hit & 255u) << shift;
    \\  if (shift == 0) {
    \\    cutoff = high - skip;
    \\    break;
    \\  }
    \\  // The next pass looks only inside the chosen high-byte bin.
    \\  need -= hit >> 16;
    \\}
    \\
    \\// One packed scan counts both strictly better rows and ties. Neither
    \\// count exceeds 8192, so the two halves cannot carry into each other.
    \\uint count = 0;
    \\#pragma unroll
    \\for (uint j = 0; j < 8; ++j)
    \\  count += keys[j] > cutoff ? 1u : (keys[j] == cutoff ? 65536u : 0u);
    \\uint pos = simd_prefix_exclusive_sum(count);
    \\uint total = simd_sum(count);
    \\if (lane == 0) shared_sums[sg] = total;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint part = shared_sums[lane];
    \\pos += simd_shuffle(simd_prefix_exclusive_sum(part), ushort(sg));
    \\uint better = pos & 65535u;
    \\uint tied = (simd_sum(part) & 65535u) + (pos >> 16);
    \\#pragma unroll
    \\for (uint j = 0; j < 8; ++j) {
    \\  if (keys[j] >= cutoff) {
    \\    uint dest = keys[j] > cutoff ? better++ : tied++;
    \\    if (dest < 256u) kept[dest] = (keys[j] << 16) | (start + j);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
;

const block_source = select_source ++
    \\if (tid < 256) out[block * 256u + tid] = kept[tid];
;

// The rows in no particular order: the token kernel needs none.
const merge_source = select_source ++
    \\if (tid < 256) {
    \\  uint item = kept[tid];
    \\  uint i = item & 65535u;
    \\  out[tid] = (i / 256u) * 8192u + (uint(src[i]) & 65535u);
    \\}
;

// Read the packed served row in place, one threadgroup per candidate.
// Four SIMD groups each handle a contiguous 256 columns.
const rescore_source =
    \\const uint slot = threadgroup_position_in_grid.x;
    \\const uint t = thread_position_in_threadgroup.x;
    \\const uint row = uint(idx[slot]);
    \\const uint g = row * 16u + t / 8u;
    \\const float val = lr_dot(lr_input(x, t * 8u), w[row * 128u + t], float(sc[g]), float(bi[g]));
    \\const float sum = simd_sum(val);
    \\threadgroup float partial[4];
    \\if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = sum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (t == 0) {
    \\  float score = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    \\  out[slot] = lr_key(float(T(score)));
    \\}
;

// One SIMD group finds the best score, then the lowest row that has it: the row an argmax over the whole head returns. A
// reserved id (`mask`, by token id) gets key 0, under every real score, as the masked argmax gives it minus infinity.
const token_source =
    \\const uint lane = thread_index_in_simdgroup;
    \\uint rows[8], keys[8];
    \\uint best = 0;
    \\#pragma unroll
    \\for (uint i = 0; i < 8; ++i) {
    \\  uint j = i * 32u + lane;
    \\  rows[i] = uint(idx[j]);
    \\  uint id = CUT ? uint(ids[rows[i]]) : rows[i];
    \\  keys[i] = MASKED && bool(mask[id]) ? 0u : uint(scores[j]);
    \\  best = max(best, keys[i]);
    \\}
    \\best = simd_max(best);
    \\uint row = 0xffffffffu;
    \\#pragma unroll
    \\for (uint i = 0; i < 8; ++i)
    \\  if (keys[i] == best) row = min(row, rows[i]);
    \\row = simd_min(row);
    \\if (lane == 0) out[0] = CUT ? uint(ids[row]) : row;
;

const Program = struct {
    name: Name,
    inputs: []const Name,
    source: Name,
    header: Name = "",
    uses_bf16: bool = false,
    handle: ?Kernel = null,

    fn get(self: *Program) !Kernel {
        if (self.handle) |k| return k;
        const names = mlx.mlx_vector_string_new_data(self.inputs.ptr, self.inputs.len);
        defer _ = mlx.mlx_vector_string_free(names);
        const outputs = [_]Name{"out"};
        const result = mlx.mlx_vector_string_new_data(&outputs, outputs.len);
        defer _ = mlx.mlx_vector_string_free(result);
        const k = mlx.mlx_fast_metal_kernel_new(self.name, names, result, self.source, self.header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        self.handle = k;
        return k;
    }

    fn run(
        self: *Program,
        s: mlx.mlx_stream,
        inputs: []const Array,
        shape: []const c_int,
        dtype: mlx.mlx_dtype,
        groups: c_int,
        threads: c_int,
        args: []const struct { Name, c_int },
    ) !Array {
        const k = try self.get();
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, groups * threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
        if (self.uses_bf16)
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        for (args) |arg|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, arg[0], arg[1]));

        const ins = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_array_free(ins);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, ins, cfg, s));
        if (mlx.mlx_vector_array_size(outs) != 1) return error.MetalKernelBadOutputCount;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
        return out;
    }
};

var low = Program{
    .name = "lesto_lr_score",
    .inputs = &.{ "z", "w", "sc", "bi" },
    .source = score_source,
    .header = dot_header,
    .uses_bf16 = true,
};
var part = Program{ .name = "lesto_lr_part", .inputs = &.{"src"}, .source = block_source, .header = block_header };
var merge = Program{ .name = "lesto_lr_merge", .inputs = &.{"src"}, .source = merge_source, .header = merge_header };
var exact = Program{
    .name = "lesto_lr_gather",
    .inputs = &.{ "x", "w", "sc", "bi", "idx" },
    .source = rescore_source,
    .header = dot_header ++ key_header,
    .uses_bf16 = true,
};
/// Threads in a group of the two select kernels: 32 SIMD groups of 32 lanes. A variable only for failPicksForTest.
var select_threads: c_int = 1024;
var token = Program{ .name = "lesto_lr_token", .inputs = &.{ "scores", "idx", "ids", "mask" }, .source = token_source };

fn firstPass(h: *const Head, x: Array, s: mlx.mlx_stream) !Array {
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_matmul(&z, x, h.projection, s));
    // Four 32-lane SIMD groups, each scoring four rows.
    const groups = @divFloor(h.rows - 1, 16) + 1;
    return low.run(s, &.{ z, h.low.w, h.low.sc, h.low.bi }, &.{ 1, h.rows }, .bfloat16, groups, 128, &.{.{ "N", h.rows }});
}

fn shortlist(y: Array, rows: c_int, s: mlx.mlx_stream) !Array {
    const blocks = @divFloor(rows - 1, 8192) + 1;
    const count = blocks * RESCORED;
    const candidates = try part.run(s, &.{y}, &.{count}, .uint32, blocks, select_threads, &.{.{ "N", rows }});
    defer _ = mlx.mlx_array_free(candidates);
    return merge.run(s, &.{candidates}, &.{RESCORED}, .uint32, 1, select_threads, &.{.{ "N", count }});
}

/// The greedy draft for the final normed state `x` (bf16, HIDDEN values), uint32 [1, 1] as an argmax over [1, 1, vocab]
/// gives it, lazy. `served` is the 4-bit head whose rows `h` projects; `ids` maps its rows to token ids (null ctx: a row is
/// its token id); `mask` (bool [vocab]) holds the ids that must never be drawn.
pub fn pick(h: *const Head, x: Array, served: Bank, ids: Array, mask: ?Array, s: mlx.mlx_stream) !Array {
    const y = try firstPass(h, x, s);
    defer _ = mlx.mlx_array_free(y);
    const idx = try shortlist(y, h.rows, s);
    defer _ = mlx.mlx_array_free(idx);
    const scores = try exact.run(s, &.{ x, served.w, served.sc, served.bi, idx }, &.{RESCORED}, .uint32, RESCORED, 128, &.{});
    defer _ = mlx.mlx_array_free(scores);
    // An input the kernel does not read under its template arguments still has to be bound.
    const cut = ids.ctx != null;
    return token.run(s, &.{ scores, idx, if (cut) ids else idx, mask orelse idx }, &.{ 1, 1 }, .uint32, 1, 32, &.{
        .{ "CUT", @intFromBool(cut) }, .{ "MASKED", @intFromBool(mask != null) },
    });
}

/// Run the pick once with the head that will serve, without and with a mask, so every kernel is compiled and has given a
/// usable token before the first request. An error means the caller must keep the whole head; MLX may have latched its own.
/// Called with no MLX error pending.
pub fn probe(h: *const Head, served: Bank, ids: Array, vocab: c_int, s: mlx.mlx_stream) !void {
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_ones(&x, &.{ 1, 1, HIDDEN }, 3, .bfloat16, s));
    const first = try probePick(h, x, served, ids, null, vocab, s);

    // The same draw with that token masked must give another one.
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_arange(&all, 0, @floatFromInt(vocab), 1, .uint32, s));
    const drawn = mlx.mlx_array_new_data(&first, &.{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(drawn);
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_equal(&mask, all, drawn, s));
    if (try probePick(h, x, served, ids, mask, vocab, s) == first) return error.MaskedTokenDrawn;
    try gpuSettled(s);
}

/// Wait for the GPU, then fail on a latched error: a command buffer that failed there latches it without failing the eval.
pub fn gpuSettled(s: mlx.mlx_stream) !void {
    try mlx.check(mlx.mlx_synchronize(s));
    if (mlx.errorPending()) return error.MlxFailure;
}

fn probePick(h: *const Head, x: Array, served: Bank, ids: Array, mask: ?Array, vocab: c_int, s: mlx.mlx_stream) !u32 {
    const t = try pick(h, x, served, ids, mask, s);
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_array_eval(t));
    const id = (mlx.mlx_array_data_uint32(t) orelse return error.NoData)[0];
    if (id >= @as(u32, @intCast(vocab))) return error.TokenOutsideVocabulary;
    return id;
}

/// Test only: how the select kernels fail, as a GPU that cannot compile them or that allows smaller threadgroups would.
pub const TestFailure = enum { none, compile, threads };

pub fn failPicksForTest(how: TestFailure) void {
    if (part.handle) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    part.handle = null;
    part.source = if (how == .compile) "this is not Metal;" else block_source;
    select_threads = if (how == .threads) 1 << 20 else 1024;
}
