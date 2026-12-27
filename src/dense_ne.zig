//! Optional Gemma shared MLP. Only the inference thread touches the lazy
//! graph. The loader borrows evaluated, immutable weights until unload; the
//! predictor has one mailbox and never borrows a request's stack.
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const log = @import("log.zig");
const Config = @import("model.zig").ModelConfig;
const c = @import("dense_ne_c");
const Atomic = std.atomic.Value;
const Array = mlx.mlx_array;

// Keep the v1 key and per-file digests byte-for-byte. Use the system's
// accelerated streaming implementation even in baseline CPU and Debug builds.
// The largest individual update is a single packed matrix, well below 4 GiB.
const Sha = struct {
    ctx: c.CC_SHA256_CTX,

    fn init() Sha {
        var h: Sha = undefined;
        _ = c.CC_SHA256_Init(&h.ctx);
        return h;
    }

    fn update(h: *Sha, data: []const u8) void {
        _ = c.CC_SHA256_Update(&h.ctx, data.ptr, @intCast(data.len));
    }

    fn finalResult(h: *Sha) Digest {
        var result: Digest = undefined;
        _ = c.CC_SHA256_Final(&result, &h.ctx);
        return result;
    }
};
const Dir = std.Io.Dir;
const alloc = std.heap.page_allocator;

pub const width = 2048;
// Padded calls cost the same even for a short tail. Never time a crossover.
pub const min_rows = 800;
const hidden = 2816;
const inner = 2112;
const layers = 30;
const factors = [layers][2]u8{
    .{ 1, 1 },  .{ 2, 2 },  .{ 2, 4 },  .{ 2, 4 },  .{ 4, 8 },   .{ 4, 2 },  .{ 4, 2 }, .{ 8, 4 },   .{ 2, 4 },  .{ 8, 8 },
    .{ 16, 8 }, .{ 8, 16 }, .{ 8, 16 }, .{ 16, 8 }, .{ 16, 16 }, .{ 8, 16 }, .{ 4, 8 }, .{ 16, 16 }, .{ 16, 8 }, .{ 8, 16 },
    .{ 8, 8 },  .{ 8, 16 }, .{ 4, 8 },  .{ 4, 4 },  .{ 4, 8 },   .{ 4, 4 },  .{ 4, 2 }, .{ 2, 4 },   .{ 2, 2 },  .{ 4, 4 },
};

// Written once before starting the server. No environment lookup in a forward.
pub var enabled = false;
pub var server_stop = Atomic(bool).init(false);

// A stuck-operation watchdog, not a latency target. A load includes
// eviction and cold page-ins; a prediction includes queueing, making the
// pool, transposing the input and reading the guard.
const operation_ns = 2 * std.time.ns_per_s;
pub const startup_seconds = 60;
pub const install_seconds = 5 * 60;
const startup_ns = startup_seconds * std.time.ns_per_s;
const poll_ns = std.time.ns_per_ms;
pub const now = c.dn_now_ns;

const Failure = enum(u8) { none, startup, load, load_timeout, prediction, prediction_timeout };
// Server lifetime, not Transformer lifetime. Do not clear on reload. The
// winning transition is also the only place that reports permanent fallback.
var failure = Atomic(Failure).init(.none);

// Only the inference thread trips the breaker. The scheduler can therefore
// retire snapshots here, including when a second model fails to start.
pub const Retirement = struct { context: *anyopaque, run: *const fn (*anyopaque) void };
pub threadlocal var retirement: ?Retirement = null;

pub fn disabled() bool {
    return failure.load(.acquire) != .none;
}

fn disable(reason: Failure, detail: []const u8, elapsed: u64) void {
    if (failure.cmpxchgStrong(.none, reason, .acq_rel, .acquire) != null) return;
    if (retirement) |hook| hook.run(hook.context);
    log.warn("[dense-ne] {s}: {s} after {d:.3} ms; GPU only until server restart\n", .{ @tagName(reason), detail, milliseconds(elapsed) });
}

pub fn startFailed(detail: []const u8, started: u64) void {
    if (!server_stop.load(.acquire)) disable(.startup, detail, now() - started);
}

fn milliseconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

fn logOperation(comptime stage: []const u8, layer: usize, elapsed: u64) void {
    if (log.isDebug()) log.debug("[dense-ne] " ++ stage ++ " layer={d} elapsed_ns={d}\n", .{ layer, elapsed });
}

fn pause(io: std.Io, event: *std.Io.Event, remaining: u64) void {
    event.waitTimeout(io, .{ .duration = .{
        .raw = .fromNanoseconds(@min(remaining, poll_ns)),
        .clock = .awake,
    } }) catch {};
    event.reset();
}

pub fn configure() void {
    const raw = std.c.getenv("LESTO_DENSE_ON_NE") orelse return;
    if (!std.mem.eql(u8, std.mem.span(raw), "1")) return;
    enabled = c.dn_supported() != 0;
    if (enabled)
        log.info("[dense-ne] Gemma 4 26B-A4B waits for engine startup before serving.\n", .{})
    else
        log.info("[dense-ne] GPU only, normal chunks: Core ML engine requires macOS 15 or later.\n", .{});
}

pub fn selected(cfg: *const Config) bool {
    return enabled and cfg.isGemma4Layers() and cfg.num_hidden_layers == layers and
        cfg.intermediate_size == inner and cfg.num_experts == 128 and
        cfg.num_experts_per_tok == 8 and cfg.moe_intermediate_size == 704 and
        cfg.num_attention_heads == 16 and cfg.num_key_value_heads == 8 and cfg.head_dim == 256 and
        cfg.global_head_dim == 512 and cfg.num_global_key_value_heads == 2 and
        cfg.vocab_size == 262144 and cfg.hidden_size == hidden and
        cfg.quant_bits == 4 and cfg.quant_mode == .affine and
        cfg.hadamard_block == 0 and cfg.hidden_act == .gelu_approx;
}

// These are maxima over the actual *scaled half* rows, not their quantizers.
const Magnitudes = extern struct { largest: f64 = 0, length: f64 = 0 };
const Bounds = [3]Magnitudes;
// This bounds exact dot products (and absolute partial sums), not an
// arbitrary long chain of rounded accumulations. For example, after 1024
// additions of 16, 1024 additions of 8.0625 can round up to steps of 16.
const limits = struct {
    const sum = 32752;
    const product = 65504;
    const fraction = 0.9;
};
const eps = 0x1p-10;
const eta = 0x1p-14;
const Norms = struct {
    l1: f64,
    l2: f64,

    fn over(self: Norms, w: Magnitudes) bool {
        const bound = @min(self.l1 * w.largest, self.l2 * w.length);
        return !std.math.isFinite(bound) or bound > limits.sum * limits.fraction;
    }
};

fn norms(comptime k: comptime_int, data: [*]const f16, t: usize) ?Norms {
    const m: f64 = data[t];
    const inv: f64 = data[width + t];
    const s1: f64 = data[2 * width + t];
    const s2: f64 = data[3 * width + t];
    if (!std.math.isFinite(m) or !std.math.isFinite(inv) or !std.math.isFinite(s1) or !std.math.isFinite(s2) or
        m < 0 or inv <= 0 or inv >= limits.sum or m * inv > 12 or
        s1 < 0 or s1 >= limits.sum or s2 < 0 or s2 >= limits.sum) return null;
    const d2 = k / (32 * 11);
    const d3 = 11;
    const c1 = 1 + 31 * eps;
    const c2 = 1 + (d2 - 1) * eps;
    const C = c1 * c2 * (1 + (d3 - 1) * eps);
    const e = 1 + eps;
    const a = (e * (C / 0.5 * s1 + c1 * c2 * d3 * eta / 0.5) + k * @max(eta, eta * inv)) / inv;
    const b = (e * e * e * (C / 0.0625 * s2 + c1 * d2 * d3 * eta / 0.125 + c1 * c2 * d3 * eta / 0.0625) +
        k * @max(e * e * eta, (eta * inv) * (eta * inv))) / (inv * inv);
    return .{
        .l1 = @min(a, k * @max(m, eta)) * (1 + 1e-12),
        .l2 = @min(@sqrt(b), @sqrt(@as(f64, k)) * @max(m, eta)) * (1 + 1e-12),
    };
}

fn overGuard(data: [*]const f16, rows: usize, bounds: Bounds) bool {
    const p = data + 4 * width;
    for (0..rows) |t| {
        const x_norm = norms(hidden, data, t) orelse return true;
        const p_norm = norms(inner, p, t) orelse return true;
        const m: f64 = p[t];
        if (m >= limits.product or m * (1 + eps) + eta > limits.product * limits.fraction or
            x_norm.over(bounds[0]) or x_norm.over(bounds[1]) or p_norm.over(bounds[2])) return true;
    }
    return false;
}

// MLX's row-joined gate and up are themselves contiguous views. Capture
// pointers only after the load-time weight evaluation; never run MLX on the
// builder thread.
fn matrix(a: Array, rows: usize, cols: usize) bool {
    if (a.ctx == null) return false;
    const shape = mlx.getShape(a);
    const stride = mlx.mlx_array_strides(a);
    return shape.len == 2 and shape[0] == rows and shape[1] == cols and stride[0] == cols and stride[1] == 1;
}

fn halfData(a: Array) ?[*]const u16 {
    return switch (mlx.mlx_array_dtype(a)) {
        .bfloat16 => mlx.mlx_array_data_bfloat16(a),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(a)),
        else => null,
    };
}

fn expand(x: u16, bf: bool) f32 {
    return if (bf) @bitCast(@as(u32, x) << 16) else @floatCast(@as(f16, @bitCast(x)));
}

const Packed = struct {
    words: []const u32,
    scales: []const u16,
    offsets: []const u16,
    bf: bool,
    cols: usize,
    group: usize,

    fn get(w: Array, s: Array, b: Array, cols: usize, rows: usize) ?Packed {
        if (!matrix(w, rows, cols / 8) or mlx.mlx_array_dtype(w) != .uint32 or s.ctx == null) return null;
        const shape = mlx.getShape(s);
        if (shape.len != 2 or shape[1] <= 0) return null;
        const groups: usize = @intCast(shape[1]);
        if (cols % groups != 0 or !matrix(s, rows, groups) or !matrix(b, rows, groups) or
            mlx.mlx_array_dtype(s) != mlx.mlx_array_dtype(b)) return null;
        const group = cols / groups;
        if (group != 32 and group != 64 and group != 128) return null;
        return .{
            .words = (mlx.mlx_array_data_uint32(w) orelse return null)[0 .. rows * cols / 8],
            .scales = (halfData(s) orelse return null)[0 .. rows * groups],
            .offsets = (halfData(b) orelse return null)[0 .. rows * groups],
            .bf = mlx.mlx_array_dtype(s) == .bfloat16,
            .cols = cols,
            .group = group,
        };
    }

    fn hash(self: Packed, h: *Sha) void {
        h.update(&.{ @intFromBool(self.bf), @intCast(self.group) });
        h.update(std.mem.sliceAsBytes(self.words));
        h.update(std.mem.sliceAsBytes(self.scales));
        h.update(std.mem.sliceAsBytes(self.offsets));
    }
};

const Producer = struct {
    src: Packed,
    factor: f32,
    control: ?c.DN_Control = null,
    maxima: Magnitudes = .{},
    squares: f64 = 0,

    // The packer streams whole groups (64 KiB calls). Keep the unfinished
    // row across callbacks; a callback boundary needn't be a row boundary.
    fn fill(raw: ?*anyopaque, offset: u64, buf: ?*anyopaque, count: usize) callconv(.c) usize {
        const self: *Producer = @ptrCast(@alignCast(raw.?));
        if (self.control) |ctl| {
            if (ctl.poll.?(ctl.context, @intFromBool(now() >= ctl.deadline_ns)) != 0) return 0;
        }
        const src = self.src;
        const out: [*]align(1) f16 = @ptrCast(buf.?);
        const first = offset / 2;
        if (first % src.group != 0 or count % (2 * src.group) != 0) return 0;
        var pos: usize = 0;
        while (pos < count / 2) : (pos += src.group) {
            const index = (first + pos) / src.group;
            const scale = expand(src.scales[index], src.bf);
            const bias = expand(src.offsets[index], src.bf);
            var j: usize = 0;
            while (j < src.group) : (j += 8) {
                const word = src.words[(first + pos + j) / 8];
                inline for (0..8) |i| {
                    const value: f32 = @floatFromInt((word >> @intCast(4 * i)) & 15);
                    const half: f16 = @floatCast(value * scale + bias);
                    const scaled: f32 = @as(f32, half) * self.factor;
                    const stored: f16 = @floatCast(scaled);
                    if (!std.math.isFinite(stored) or @as(f32, stored) != scaled) return 0;
                    out[pos + j + i] = stored;
                    const v: f64 = stored;
                    self.maxima.largest = @max(self.maxima.largest, @abs(v));
                    self.squares += v * v;
                }
            }
            if ((first + pos + src.group) % src.cols == 0) {
                self.maxima.length = @max(self.maxima.length, @sqrt(self.squares));
                self.squares = 0;
            }
        }
        return count;
    }
};

const Name = [*:0]const u8;
const Shape = [4]u32;
fn channels(k: u32) Shape {
    return .{ 1, k, 1, width };
}

fn tensor(name: Name, dtype: u32, shape: []const u32) c.CP_Tensor {
    var t = c.CP_Tensor{ .name = name, .type = dtype, .rank = @intCast(shape.len), .dims = @splat(0) };
    @memcpy(t.dims[0..shape.len], shape);
    return t;
}

// Own inline bytes and argument lists until cp_build returns. Only the
// three large OIHW blobs come from fill callbacks.
const Graph = struct {
    constants: [48]c.CP_Constant = undefined,
    bytes: [48][64]u8 = undefined,
    ops: [80]c.CP_Op = undefined,
    args: [80][9][*c]const u8 = undefined,
    nc: usize = 0,
    no: usize = 0,

    fn constant(self: *Graph, name: Name, dtype: u32, shape: []const u32, value: anytype) void {
        const raw = std.mem.asBytes(&value);
        const dst = self.bytes[self.nc][0..raw.len];
        @memcpy(dst, raw);
        self.constants[self.nc] = .{ .tensor = tensor(name, dtype, shape), .bytes = raw.len, .data = @ptrCast(dst) };
        self.nc += 1;
    }

    fn scalar(self: *Graph, name: Name, value: f16) void {
        self.constant(name, c.CP_FP16, &.{}, value);
    }

    fn weight(self: *Graph, name: Name, p: *Producer, rows: u32, cols: u32) void {
        self.constants[self.nc] = .{
            .tensor = tensor(name, c.CP_FP16, &.{ rows, cols, 1, 1 }),
            .bytes = 2 * rows * cols,
            .fill = Producer.fill,
            .context = p,
            .blob = 1,
        };
        self.nc += 1;
    }

    fn op(self: *Graph, kind: Name, name: Name, shape: Shape, args: []const Name) void {
        for (args, 0..) |arg, i| self.args[self.no][i] = arg;
        self.ops[self.no] = .{
            .kind = kind,
            .output = tensor(name, c.CP_FP16, &shape),
            .inputs = &self.args[self.no],
            .input_count = args.len,
        };
        self.no += 1;
    }

    fn guardPart(self: *Graph, comptime z: [:0]const u8, comptime k: u32) void {
        @setEvalBranchQuota(10_000);
        const one = channels(1);
        self.op("abs", z ++ "_abs", channels(k), &.{z.ptr});
        self.op("reduce_max", z ++ "_m", one, &.{ z ++ "_abs", "axes" });
        self.op("maximum", z ++ "_safe", one, &.{ z ++ "_m", "floor_m" });
        self.op("real_div", z ++ "_inv", one, &.{ "eight", z ++ "_safe" });
        self.op("mul", z ++ "_v", channels(k), &.{ z ++ "_abs", z ++ "_inv" });
        self.op("mul", z ++ "_w", channels(k), &.{ z ++ "_v", z ++ "_v" });
        inline for (.{ "_s1", "_s2" }, 0..) |sum, which| {
            var prev: Name = if (which == 0) z ++ "_v" else z ++ "_w";
            comptime var rest = k;
            inline for (.{ 32, k / (32 * 11), 11 }, 0..) |d, i| {
                rest /= d;
                const base = z ++ sum ++ std.fmt.comptimePrint("_{d}", .{i});
                const shape = Shape{ 1, d, rest, width };
                const w: f16 = if (i == 2) 0.5 else if (i == 1 and which == 1) 0.125 else 1;
                self.constant(base ++ "_shape", c.CP_INT32, &.{4}, shape);
                self.constant(base ++ "_weights", c.CP_FP16, &.{ 1, d, 1, 1 }, @as([d]f16, @splat(w)));
                self.op("reshape", base ++ "_view", shape, &.{ prev, base ++ "_shape" });
                const out: Name = if (i == 2) z ++ sum else base;
                self.op("conv", out, .{ 1, 1, rest, width }, &.{ base ++ "_view", base ++ "_weights" });
                prev = out;
            }
        }
    }

    fn build(self: *Graph, control: c.DN_Control, path: [:0]const u8, input: [3]Packed, layer: usize) !Bounds {
        @setEvalBranchQuota(10_000);
        const sg: f32 = @floatFromInt(factors[layer][0]);
        const su: f32 = @floatFromInt(factors[layer][1]);
        var weights = [_]Producer{
            .{ .src = input[0], .factor = sg, .control = control },
            .{ .src = input[1], .factor = su, .control = control },
            .{ .src = input[2], .factor = 1, .control = control },
        };
        self.weight("gate", &weights[0], inner, hidden);
        self.weight("up", &weights[1], inner, hidden);
        self.weight("down", &weights[2], hidden, inner);
        self.scalar("zero", 0);
        self.scalar("four", 4);
        self.scalar("half_sg", @floatCast(0.5 * sg));
        const coeff = [_]f16{ 0.99755859375, -0.38037109375, -0.126708984375, 0.08660888671875, -0.0145263671875, 0.00070953369140625 };
        inline for (coeff, 0..) |v, i| self.scalar(std.fmt.comptimePrint("c{d}", .{i}), v);
        const a = channels(inner);
        self.op("conv", "g", a, &.{ "x", "gate" });
        self.op("abs", "ag", a, &.{"g"});
        if (sg != 1) {
            self.scalar("inv_sg", @floatCast(1 / sg));
            self.op("mul", "unscaled", a, &.{ "ag", "inv_sg" });
        }
        self.op("clip", "a", a, &.{ if (sg == 1) "ag" else "unscaled", "zero", "four" });
        var q: Name = "c5";
        inline for (.{ "4", "3", "2", "1", "0" }) |i| {
            self.op("mul", "qa" ++ i, a, if (i[0] == '4') &.{ "a", q } else &.{ q, "a" });
            self.op("add", "q" ++ i, a, &.{ "qa" ++ i, "c" ++ i });
            q = "q" ++ i;
        }
        self.op("mul", "half_a", a, &.{ "a", "half_sg" });
        self.op("mul", "qq", a, &.{ q, q });
        self.op("mul", "corr", a, &.{ "half_a", "qq" });
        self.op("relu", "positive", a, &.{"g"});
        self.op("sub", "h", a, &.{ "positive", "corr" });
        self.op("conv", "u", a, &.{ "x", "up" });
        self.op("mul", "p", a, &.{ "h", "u" });
        self.op("conv", "y", channels(hidden), &.{ "p", "down" });

        self.constant("axes", c.CP_INT32, &.{1}, [1]i32{1});
        self.constant("axis", c.CP_INT32, &.{}, @as(i32, 1));
        self.scalar("eight", 8);
        self.scalar("floor_m", 0x1p-11);
        self.guardPart("x", hidden);
        self.guardPart("p", inner);
        self.op("concat", "guard", channels(8), &.{ "axis", "x_m", "x_inv", "x_s1", "x_s2", "p_m", "p_inv", "p_s1", "p_s2" });
        const x = tensor("x", c.CP_FP16, &channels(hidden));
        const outputs = [_][*c]const u8{ "y", "guard" };
        const spec = c.CP_Graph{
            .inputs = &x,
            .input_count = 1,
            .constants = &self.constants,
            .constant_count = self.nc,
            .ops = &self.ops,
            .op_count = self.no,
            .outputs = &outputs,
            .output_count = outputs.len,
        };
        // All borrowed graph data is consumed here, before entering Core ML.
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const package = try std.mem.printSentinel(&buf, "{s}.mlpackage", .{path}, 0);
        const rc = c.cp_build(&spec, package.ptr, null);
        if (rc == c.CP_IO) return error.PackageWriteFailed;
        if (rc != c.CP_OK) return error.InvalidPackage;
        if (c.dn_compile(control, package.ptr, path.ptr) == 0) return error.CompileOrInstallFailed;
        return .{ weights[0].maxima, weights[1].maxima, weights[2].maxima };
    }
};

// One installed set, keyed by content, not by executable version. The
// manifest is published LAST; Core ML only ever loads these final URLs.
const format = "dense-ne-v1";
// Do not restore prefixes made by the former timing-dependent policy.
// Independent of the compiled-model key and installation directory.
pub const prefix_layout = "dense-ne-fixed-v2";
const folder = "dense-ne";
const cap = 1_250_000_000;
const Digest = [32]u8;
const Manifest = extern struct {
    key: Digest,
    bounds: [layers]Bounds,
    contents: Digest,
    checksum: Digest,

    fn digest(self: *const Manifest) Digest {
        var h = Sha.init();
        h.update(self.key[0..]);
        h.update(std.mem.asBytes(&self.bounds));
        h.update(&self.contents);
        return h.finalResult();
    }
};

extern "c" fn flock(fd: c_int, operation: c_int) c_int;

fn rootPath(buf: []u8) ![]const u8 {
    const home = std.mem.span(std.c.getenv("HOME") orelse return error.NoHome);
    if (!std.fs.path.isAbsolute(home)) return error.NoHome;
    return std.fmt.bufPrint(buf, "{s}/.lesto", .{home});
}

fn lock(dir: Dir) !void {
    // Lock the parent so an uninstall/reinstall cannot split the lock.
    const rc = flock(dir.handle, 2 | 4); // LOCK_EX | LOCK_NB
    if (rc != 0) return if (std.c.errno(rc) == .AGAIN) error.DenseCacheBusy else error.CacheLockFailed;
}

// Model loads are serialized on the inference thread. A successful loader
// holds the one installation lock until unload. Don't even probe Core ML
// for a second resident checkpoint, or mistake our own flock for a fault.
var local_owner = Atomic(bool).init(false);

fn layerPath(buf: []u8, root: []const u8, layer: usize) ![:0]const u8 {
    return try std.mem.printSentinel(buf, "{s}/" ++ folder ++ "/layer-{d}.mlmodelc", .{ root, layer }, 0);
}

const Tree = struct {
    bytes: u64 = 0,
    hash: Digest = @splat(0),

    fn account(self: *Tree, size: u64) !void {
        if (size > cap - @sizeOf(Manifest) - self.bytes) return error.CacheTooLarge;
        self.bytes += size;
    }

    // Hash relative names and ALL bytes, independent of enumeration order.
    // null stop means count only (clear must also handle an oversize set).
    fn visit(self: *Tree, io: std.Io, dir: Dir, prefix: []const u8, stop: ?*const Atomic(bool)) anyerror!void {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (stop) |flag| if (flag.load(.acquire)) return error.Stopped;
            if (entry.kind == .directory) {
                const child = try dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false });
                defer child.close(io);
                var buf: [std.fs.max_path_bytes]u8 = undefined;
                const path = try std.fmt.bufPrint(&buf, "{s}{s}/", .{ prefix, entry.name });
                try self.visit(io, child, path, stop);
                continue;
            }
            if (entry.kind != .file) {
                if (stop != null) return error.InvalidCache;
                continue;
            }
            const file = try dir.openFile(io, entry.name, .{ .follow_symlinks = false });
            defer file.close(io);
            const size = (try file.stat(io)).size;
            if (stop == null) {
                self.bytes = try std.math.add(u64, self.bytes, size);
                continue;
            }
            try self.account(size);
            var h = Sha.init();
            h.update(prefix);
            h.update(entry.name);
            h.update(&.{0});
            try hashFile(&h, io, file, size, stop.?);
            const digest = h.finalResult();
            for (&self.hash, digest) |*byte, v| byte.* ^= v;
        }
    }

    fn hashFile(h: *Sha, io: std.Io, file: std.Io.File, size: u64, stop: *const Atomic(bool)) !void {
        var buf: [256 * 1024]u8 = undefined;
        var pos: u64 = 0;
        while (pos < size) {
            if (stop.load(.acquire)) return error.Stopped;
            const n = @min(size - pos, buf.len);
            if (try file.readPositionalAll(io, buf[0..n], pos) != n) return error.InvalidCache;
            h.update(buf[0..n]);
            pos += n;
        }
    }

    fn layer(self: *Tree, io: std.Io, cache: Dir, i: usize, stop: *const Atomic(bool)) !void {
        var buf: [64]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "layer-{d}.mlmodelc/", .{i});
        const dir = try cache.openDir(io, path[0 .. path.len - 1], .{ .iterate = true, .follow_symlinks = false });
        defer dir.close(io);
        const before = self.bytes;
        try self.visit(io, dir, path, stop);
        if (self.bytes == before) return error.InvalidCache;
    }
};

// Check the top level separately: no partial package, pending manifest,
// extra file or extra layer. Tree.layer opens each required directory.
fn checkRoot(io: std.Io, cache: Dir, published: bool) !void {
    var count: usize = 0;
    var it = cache.iterate();
    while (try it.next(io)) |entry| {
        if (published and std.mem.eql(u8, entry.name, "manifest") and entry.kind == .file) continue;
        if (entry.kind != .directory) return error.InvalidCache;
        count += 1;
    }
    if (count != layers) return error.InvalidCache;
}

const disk_note = "macOS may retain ~1.09 GB per system copy (not measurable or removable here; " ++
    "renaming the program, moving models or clearing Core ML caches can add copies; cleanup timing unknown)";

pub fn clear(io: std.Io) !void {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = try rootPath(&buf);
    var removed: u64 = 0;
    const parent: ?Dir = Dir.openDirAbsolute(io, root, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (parent) |dir| {
        defer dir.close(io);
        try lock(dir);
        if (dir.openDir(io, folder, .{ .iterate = true, .follow_symlinks = false })) |cache| {
            defer cache.close(io);
            var tree: Tree = .{};
            try tree.visit(io, cache, "", null);
            removed = tree.bytes;
        } else |err| if (err != error.FileNotFound) return err;
        try dir.deleteTree(io, folder);
    }
    std.debug.print("Dense models: removed {d} logical file bytes; no Lesto dense cache left. " ++ disk_note ++ ".\n", .{removed});
}

fn readInstalled(io: std.Io, dir: Dir, key: Digest, stop: *const Atomic(bool)) !Manifest {
    const cache = try dir.openDir(io, folder, .{ .iterate = true, .follow_symlinks = false });
    defer cache.close(io);
    var m: Manifest = undefined;
    const bytes = std.mem.asBytes(&m);
    const st = try cache.statFile(io, "manifest", .{ .follow_symlinks = false });
    if (st.kind != .file or st.size != bytes.len) return error.InvalidCache;
    const file = try cache.openFile(io, "manifest", .{ .follow_symlinks = false });
    defer file.close(io);
    if (try file.readPositionalAll(io, bytes, 0) != bytes.len or
        !std.mem.eql(u8, &m.checksum, &m.digest())) return error.InvalidCache;
    if (!std.mem.eql(u8, &key, &m.key)) return error.StaleCache;
    try checkRoot(io, cache, true);
    var tree: Tree = .{};
    for (0..layers) |i| try tree.layer(io, cache, i, stop);
    if (!std.mem.eql(u8, &tree.hash, &m.contents)) return error.InvalidCache;
    diskLog(tree.bytes);
    return m;
}

fn diskLog(bytes: u64) void {
    log.info("[dense-ne] {d} logical bytes installed (cap {d}, excludes scratch and system copies). " ++ disk_note ++ ". Remove Lesto files: lesto clear-dense-ne\n", .{ bytes + @sizeOf(Manifest), cap });
}

const Times = struct {
    key: f64 = 0,
    check: f64 = 0,
    build: f64 = 0,
    plan: f64 = 0,
    load: f64 = 0,

    fn lap(mark: *u64) f64 {
        const end = now();
        const ns = end - mark.*;
        mark.* = end;
        return @as(f64, @floatFromInt(ns)) / std.time.ns_per_s;
    }
};

fn publish(io: std.Io, cache: Dir, manifest: *const Manifest) !void {
    try checkRoot(io, cache, false);
    {
        const file = try cache.createFile(io, "pending", .{ .exclusive = true });
        defer file.close(io);
        try file.writeStreamingAll(io, std.mem.asBytes(manifest));
        try file.sync(io);
    }
    try cache.rename("pending", cache, "manifest", io);
    if (std.c.fsync(cache.handle) != 0) return error.CacheSyncFailed;
}

fn installedOrRebuild(s: *Service, dir: Dir, key: Digest) !?Manifest {
    return readInstalled(s.io, dir, key, &s.stop) catch |err| switch (err) {
        error.FileNotFound, error.InvalidCache, error.StaleCache, error.CacheTooLarge, error.NotDir, error.SymLinkLoop => {
            s.installing.store(true, .release);
            log.info("[dense-ne] cache missing, incomplete or rejected ({s}); rebuilding\n", .{@errorName(err)});
            return null;
        },
        else => return err, // don't evict a valid installation on transient I/O failure
    };
}

fn install(s: *Service, dir: Dir, root: []const u8, times: *Times) !Manifest {
    var sw = now();
    var h = Sha.init();
    h.update(format);
    h.update(std.mem.asBytes(&factors));
    for (&s.weights) |*triple| {
        if (s.stop.load(.acquire)) return error.Stopped;
        for (triple) |w| w.hash(&h);
    }
    const key = h.finalResult();
    times.key = Times.lap(&sw);
    const installed = try installedOrRebuild(s, dir, key);
    times.check = Times.lap(&sw);
    if (installed) |m| return m;
    if (s.stop.load(.acquire)) return error.Stopped;

    // One locked set. Do not retain both a stale and a new GB-sized copy.
    try dir.deleteTree(s.io, folder);
    try dir.createDir(s.io, folder, .fromMode(0o700));
    errdefer {
        if (dir.deleteTree(s.io, folder)) |_|
            log.warn("[dense-ne] installation aborted; partial set removed\n", .{})
        else |err|
            log.warn("[dense-ne] cleanup failed ({s}); cache files may remain\n", .{@errorName(err)});
    }
    const cache = try dir.openDir(s.io, folder, .{ .iterate = true, .follow_symlinks = false });
    defer cache.close(s.io);
    var manifest: Manifest = undefined;
    manifest.key = key;
    var tree: Tree = .{};
    for (0..layers) |i| {
        if (s.stop.load(.acquire)) return error.Stopped;
        var graph = Graph{};
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        manifest.bounds[i] = try graph.build(s.control(), try layerPath(&buf, root, i), s.weights[i], i);
        times.build += Times.lap(&sw);
        // Count and hash each completed layer once, including all its files.
        try tree.layer(s.io, cache, i, &s.stop);
        times.check += Times.lap(&sw);
    }
    manifest.contents = tree.hash;
    manifest.checksum = manifest.digest();
    if (s.stop.load(.acquire)) return error.Stopped;
    try publish(s.io, cache, &manifest);
    times.build += Times.lap(&sw);
    diskLog(tree.bytes);
    return manifest;
}

// Tile the layout change so both sides are contiguous. This is the only
// conversion of the MLX activation: straight into the IOSurface, on the
// predictor thread, while the inference thread submits the experts.
fn packInput(dst: [*]f16, src: [*]const u16, rows: usize, bf: bool) void {
    @setEvalBranchQuota(10_000);
    const V = @Vector(8, f16);
    const whole = rows - rows % 8;
    var block: usize = 0;
    while (block < whole) : (block += 64) {
        // Finish a destination cache line before leaving this group of
        // channels; a walk across all 2816 rows thrashes the TLB.
        var col: usize = 0;
        while (col < hidden) : (col += 8) {
            var t = block;
            while (t < @min(whole, block + 64)) : (t += 8) {
                var a: [8]V = undefined;
                inline for (0..8) |i| {
                    const pos = (t + i) * hidden + col;
                    const bits: @Vector(8, u16) = src[pos..][0..8].*;
                    if (bf) {
                        const words: @Vector(8, u32) = @intCast(bits);
                        const floats: @Vector(8, f32) = @bitCast(words << @as(@Vector(8, u5), @splat(16)));
                        a[i] = @floatCast(floats);
                    } else a[i] = @bitCast(bits);
                }
                // Pair rows, then pairs of rows, then the two four-row halves.
                inline for (.{ 1, 2, 4 }) |step| {
                    inline for (0..8) |i| {
                        if (i & step != 0) continue;
                        const l = a[i];
                        const r = a[i + step];
                        const masks = comptime blk: {
                            var lo: @Vector(8, i32) = undefined;
                            var hi: @Vector(8, i32) = undefined;
                            for (0..8) |j| {
                                const base: i32 = @intCast(j & ~@as(usize, step));
                                lo[j] = if (j & step == 0) base else ~base;
                                hi[j] = if (j & step == 0) base + step else ~(base + step);
                            }
                            break :blk .{ lo, hi };
                        };
                        a[i] = @shuffle(f16, l, r, masks[0]);
                        a[i + step] = @shuffle(f16, l, r, masks[1]);
                    }
                }
                inline for (0..8) |i| dst[(col + i) * width + t ..][0..8].* = a[i];
            }
        }
    }
    if (whole < width) {
        for (0..hidden) |col| {
            for (whole..rows) |i| dst[col * width + i] = @floatCast(expand(src[i * hidden + col], bf));
            @memset(dst[col * width + rows ..][0 .. width - rows], 0);
        }
    }
}

fn unpack(result: c.DN_Output, rows: usize, dtype: mlx.mlx_dtype, layer: usize, stream: mlx.mlx_stream) !Array {
    // The CV pool cannot recycle this surface while an MLX view (including
    // pending GPU work) holds the lease. MLX may also copy and return it now.
    const raw = mlx.mlx_array_new_data_managed_payload(result.data.?, &.{ 1, hidden, width }, 3, .float16, result.lease, c.dn_return);
    if (raw.ctx == null) {
        // Out of memory: MLX threw before it took the lease over.
        c.dn_return(result.lease);
        return error.NoSurface;
    }
    defer _ = mlx.mlx_array_free(raw);
    var real = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(real);
    try mlx.check(mlx.mlx_slice(&real, raw, &.{ 0, 0, 0 }, 3, &.{ 1, hidden, @intCast(rows) }, 3, &.{ 1, 1, 1 }, 3, stream));
    var transposed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(transposed);
    try mlx.check(mlx.mlx_transpose_axes(&transposed, real, &.{ 0, 2, 1 }, 3, stream));
    const divisor = mlx.mlx_array_new_float(@floatFromInt(@as(u32, factors[layer][0]) * factors[layer][1]));
    defer _ = mlx.mlx_array_free(divisor);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_divide(&y, transposed, divisor, stream));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, y, dtype, stream));
    return out;
}

// Empty = 0, leased to the predictor = 1, otherwise layer index + 2.
// Only the loader may replace a handle, and only after acquiring its tag.
const Slot = struct {
    tag: Atomic(usize) = .init(0),
    model: ?*anyopaque = null,

    fn evict(self: *Slot, control: c.DN_Control) bool {
        const tag = self.tag.load(.acquire);
        if (tag == 1 or self.tag.cmpxchgStrong(tag, 0, .acq_rel, .acquire) != null) return false;
        if (self.model) |m| c.dn_release(control, m);
        self.model = null;
        return true;
    }
};

// Only referenced by test builds. Inject at the worker boundary, not by
// bypassing the forward or substituting a second implementation of it.
pub const TestFault = enum { none, failed, late, guard };
pub var test_fault: TestFault = .none;
pub var test_counts: Counts = .{};

const State = enum(u8) { idle, running, abandoned, done };
const Answer = union(enum) {
    failed,
    timeout,
    guard,
    ready: c.DN_Output,

    fn discard(self: Answer) void {
        if (self == .ready) c.dn_return(self.ready.lease);
    }
};

const Job = struct {
    state: Atomic(State) = .init(.idle),
    deadline: u64 = 0,
    layer: usize = undefined,
    rows: usize = undefined,
    input: Array = .{},
    source: [*]const u16 = undefined,
    dtype: mlx.mlx_dtype = undefined,
    answer: Answer = undefined,
    fault: if (builtin.is_test) TestFault else void = if (builtin.is_test) .none else {},

    fn predict(self: *Job, control: c.DN_Control, buffers: *anyopaque, model: *anyopaque, bounds: Bounds) Answer {
        if (builtin.is_test) switch (self.fault) {
            .failed => return .failed,
            .guard => {
                // A saturated product, independent of Debug-mode prediction timing.
                var stats: [8 * width]f16 = @splat(0);
                stats[width] = 16384;
                stats[4 * width] = limits.product;
                stats[5 * width] = 0x1p-13;
                return if (overGuard(&stats, 1, bounds)) .guard else .failed;
            },
            else => {},
        };
        const dest = c.dn_input(buffers);
        if (dest == null) return .failed;
        packInput(@ptrCast(dest), self.source, self.rows, self.dtype == .bfloat16);
        const data = c.dn_predict(control, model, buffers);
        if (data == null) return .failed;
        const over = overGuard(@ptrCast(data), self.rows, bounds);
        var output: c.DN_Output = undefined;
        if (c.dn_finish(buffers, if (over) null else &output) == 0) return .failed;
        return if (over) .guard else .{ .ready = output };
    }

    fn publish(self: *Job, result: Answer) void {
        // Judge completion here, not when the GPU lets the consumer run.
        // Conversely a late publication cannot win just because the GPU
        // happened to be even slower.
        const layer = self.layer;
        const finished = now();
        const elapsed = finished - (self.deadline -| operation_ns);
        if (finished >= self.deadline) {
            result.discard();
            self.answer = .timeout;
        } else self.answer = result;
        if (self.state.cmpxchgStrong(.running, .done, .acq_rel, .acquire) != null) {
            self.answer.discard();
            self.state.store(.idle, .release);
        }
        // The next submission can already own the mailbox.
        logOperation("prediction", layer, elapsed);
    }

    // One atomic decision. If the worker loses this race, *it* owns all
    // cleanup. No future prompt can observe an abandoned answer.
    fn take(self: *Job) ?Answer {
        if (self.state.cmpxchgStrong(.running, .abandoned, .acq_rel, .acquire) == null) {
            return null;
        }
        std.debug.assert(self.state.load(.acquire) == .done);
        const answer = self.answer;
        self.state.store(.idle, .release);
        return answer;
    }
};

pub const Service = struct {
    const LoadState = enum(u8) { idle, active, failed, timeout };
    const slot_count = 3;
    const releasing_buffers = slot_count + 1;
    const returning_lease = releasing_buffers + 1;

    io: std.Io,
    lock_fd: c_int = -1,
    startup_deadline: u64 = 0,
    installing: Atomic(bool) = .init(false),
    initialized: std.Io.Event = .unset,
    startup_error: ?anyerror = null,
    warm_failed: Atomic(bool) = .init(false),
    changed: std.Io.Event = .unset,
    // Test completions run only after a real wait, without racing a sleep.
    after_wait: if (builtin.is_test) ?*const fn (*Service) void else void = if (builtin.is_test) null else {},
    weights: [layers][3]Packed = undefined,
    // Keep references, not copies, even if a registry drops its map first.
    owners: mlx.mlx_vector_array = .{},
    bounds: [layers]Bounds = undefined,
    loader: std.Thread = undefined,
    wake_loader: std.Io.Event = .unset,
    wake_predictor: std.Io.Event = .unset,
    stop: Atomic(bool) = .init(false),
    // Set by the inference thread at admission; cleared when it retires the engine tier.
    ready: Atomic(bool) = .init(false),
    claimed: Atomic(bool) = .init(false),
    submitted_ns: Atomic(u64) = .init(0),
    wanted: Atomic(usize) = .init(layers),
    window_end: Atomic(usize) = .init(layers),
    load_cancelled: bool = false, // loader and its synchronous poll only
    // The loader publishes a fault to the prompt, never touches its cache.
    // end() closes this mailbox even on a cancellation or a forward error.
    load_state: Atomic(LoadState) = .init(.idle),
    load_elapsed: u64 = 0,
    // Nonzero between prompts: predictor first, then one step per slot.
    // Only the owner of the current step may advance it.
    draining: Atomic(usize) = .init(0),
    slots: [slot_count]Slot = @splat(.{}),
    job: Job = .{},

    pub fn start(io: std.Io, ml: anytype, start_ns: u64) ?*Service {
        if (local_owner.load(.acquire)) {
            log.info("[dense-ne] another resident model owns the dense cache; this model will use the GPU\n", .{});
            return null;
        }
        // Only the local-owner case is a per-model opt-out. Once spawned,
        // awaitStartup owns the failure decision, including a foreign lock.
        var started = false;
        defer if (!started) startFailed("incompatible weights or worker could not start", start_ns);
        const s = alloc.create(Service) catch return null;
        s.* = .{ .io = io, .startup_deadline = start_ns + startup_ns };
        defer if (!started) alloc.destroy(s);
        if (ml.len != layers) return null;
        const had_error = mlx.errorPending();
        s.owners = mlx.mlx_vector_array_new();
        defer if (!started) {
            _ = mlx.mlx_vector_array_free(s.owners);
            mlx.dropLatchedErrorUnless(had_error);
        };
        if (s.owners.ctx == null) return null;
        for (ml, &s.weights) |*lw, *w| {
            if (lw.mlp != .moe) return null;
            const sm = lw.shared_mlp orelse return null;
            w.* = .{
                Packed.get(sm.gate_w, sm.gate_s, sm.gate_b, hidden, inner) orelse return null,
                Packed.get(sm.up_w, sm.up_s, sm.up_b, hidden, inner) orelse return null,
                Packed.get(sm.down_w, sm.down_s, sm.down_b, inner, hidden) orelse return null,
            };
            for ([_]Array{ sm.gate_w, sm.gate_s, sm.gate_b, sm.up_w, sm.up_s, sm.up_b, sm.down_w, sm.down_s, sm.down_b }) |a| {
                if (mlx.mlx_vector_array_append_value(s.owners, a) != 0) return null;
            }
        }
        s.loader = std.Thread.spawn(.{}, run, .{s}) catch return null;
        started = true;
        s.awaitStartup(start_ns);
        return s;
    }

    // The loader announces a rebuild before deleting anything. Both
    // deadlines run from the original start, including the cache check.
    fn startupDeadline(s: *const Service) u64 {
        if (!s.installing.load(.acquire)) return s.startup_deadline;
        return s.startup_deadline + (install_seconds - startup_seconds) * std.time.ns_per_s;
    }

    // No late worker can reopen this gate. On timeout keep the owned
    // references until unload, rather than joining a possibly stuck builder
    // on the admission path.
    fn awaitStartup(s: *Service, start_ns: u64) void {
        while (!s.stopping()) {
            // Sample the clock *after* observing publication. A preemption
            // here must not admit a worker that published after the bound.
            const published = s.initialized.isSet();
            const t = now();
            const deadline = s.startupDeadline();
            if (t >= deadline or published) {
                const installing = deadline != s.startup_deadline;
                const mode: []const u8 = if (installing) "installation" else "cached startup";
                const limit: u64 = if (installing) install_seconds else startup_seconds;
                if (t >= deadline or s.startup_error != null) {
                    const reason = if (t >= deadline) "deadline" else @errorName(s.startup_error.?);
                    var buf: [256]u8 = undefined;
                    const detail = std.fmt.bufPrint(&buf, "{s} ({d} s limit): {s}", .{ mode, limit, reason }) catch reason;
                    startFailed(detail, start_ns);
                    break;
                }
                s.ready.store(true, .release);
                log.info("[dense-ne] {s} ({d} s limit) waited {d:.3} ms\n", .{ mode, limit, milliseconds(t - start_ns) });
                return;
            }
            // Unlike a layer notification this event is sticky.
            s.initialized.waitTimeout(s.io, .{ .duration = .{
                .raw = .fromNanoseconds(@min(deadline - t, poll_ns)),
                .clock = .awake,
            } }) catch {};
            if (builtin.is_test) s.testStep();
        }
        s.requestStop();
    }

    fn testStep(s: *Service) void {
        const step = s.after_wait orelse return;
        s.after_wait = null;
        step(s);
    }

    fn until(s: *Service, deadline: u64) c.DN_Control {
        return .{ .context = s, .poll = poll, .lock_fd = s.lock_fd, .test_stall = 0, .deadline_ns = deadline };
    }

    fn control(s: *Service) c.DN_Control {
        // Standalone graph/plan probes have no startup gate.
        return s.until(if (s.startup_deadline == 0 or s.ready.load(.acquire)) now() + startup_ns else s.startupDeadline());
    }

    fn poll(raw: ?*anyopaque, expired: c_int) callconv(.c) c_int {
        const s: *Service = @ptrCast(@alignCast(raw.?));
        return @intFromBool(expired != 0 or s.stopping() or s.warm_failed.load(.acquire));
    }

    fn pollPrediction(raw: ?*anyopaque, expired: c_int) callconv(.c) c_int {
        const s: *Service = @ptrCast(@alignCast(raw.?));
        return @intFromBool(poll(raw, expired) != 0 or s.job.state.load(.acquire) == .abandoned);
    }

    fn pollLoad(raw: ?*anyopaque, expired: c_int) callconv(.c) c_int {
        const s: *Service = @ptrCast(@alignCast(raw.?));
        if (s.wanted.load(.acquire) == layers) s.load_cancelled = true;
        return @intFromBool(s.load_cancelled or poll(raw, expired) != 0);
    }

    fn stopping(s: *Service) bool {
        return s.stop.load(.acquire) or server_stop.load(.acquire) or disabled();
    }

    fn requestStop(s: *Service) void {
        s.stop.store(true, .release);
        s.wake_loader.set(s.io);
        s.wake_predictor.set(s.io);
        s.changed.set(s.io);
    }

    pub fn deinit(s: *Service) void {
        s.requestStop();
        s.loader.join();
        _ = mlx.mlx_vector_array_free(s.owners);
        alloc.destroy(s);
    }

    fn run(s: *Service) void {
        s.serve() catch |err| {
            s.startup_error = err;
            s.initialized.set(s.io);
        };
    }

    const Stage = enum { plan, load };

    // Check *each* plan and pay first-load specialization before advertising
    // readiness. Parallelize independent URLs within the same three-model
    // budget as serving. Admit only the complete set: neither a plan
    // rejection nor a failed probe may leave a machine-specific layer mask.
    fn stripe(s: *Service, root: []const u8, stage: Stage, lane: usize) void {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        var i = lane;
        while (i < layers and !s.stopping() and !s.warm_failed.load(.acquire)) : (i += s.slots.len) {
            const path = layerPath(&buf, root, i) catch return s.warm_failed.store(true, .release);
            switch (stage) {
                .plan => if (c.dn_plan(s.control(), path.ptr) != 1)
                    return s.warm_failed.store(true, .release),
                .load => {
                    const m = c.dn_load(s.control(), path.ptr) orelse return s.warm_failed.store(true, .release);
                    c.dn_release(s.control(), m);
                },
            }
        }
    }

    fn warm(s: *Service, root: []const u8, stage: Stage) !void {
        var helpers: [2]?std.Thread = @splat(null);
        for (&helpers, 1..) |*thread, lane| {
            thread.* = std.Thread.spawn(.{}, stripe, .{ s, root, stage, lane }) catch null;
        }
        s.stripe(root, stage, 0);
        for (helpers, 1..) |thread, lane| {
            if (thread) |t| t.join() else s.stripe(root, stage, lane);
        }
        if (s.stopping()) return error.Stopped;
        if (s.warm_failed.load(.acquire)) return error.EngineWarmupFailed;
    }

    // These are idle mailbox waits, not Core ML waits. Consume the wake
    // with acquire: a set racing the reset must publish its new command too.
    fn waitForWork(s: *Service, event: *std.Io.Event) void {
        while (!s.stop.load(.acquire)) {
            event.waitTimeout(s.io, .{ .duration = .{
                .raw = .fromSeconds(1),
                .clock = .awake,
            } }) catch continue;
            break;
        }
        _ = @atomicRmw(std.Io.Event, event, .Xchg, .unset, .acq_rel);
    }

    fn lockInstallation(s: *Service, dir: Dir) !void {
        try lock(dir);
        s.lock_fd = dir.handle;
        local_owner.store(true, .release);
    }

    fn closeInstallation(s: *Service, dir: Dir) void {
        dir.close(s.io);
        if (s.lock_fd < 0) return;
        s.lock_fd = -1;
        local_owner.store(false, .release);
    }

    fn serve(s: *Service) !void {
        if (c.dn_available(s.control()) == 0) return error.Unsupported;
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = try rootPath(&path_buf);
        const dir = try Dir.cwd().createDirPathOpen(s.io, root, .{});
        defer s.closeInstallation(dir);
        try s.lockInstallation(dir);
        var times: Times = .{};
        const manifest = try install(s, dir, root, &times);
        s.bounds = manifest.bounds;
        var sw = now();
        try s.warm(root, .plan);
        times.plan = Times.lap(&sw);
        try s.warm(root, .load);
        times.load = Times.lap(&sw);
        const predictor = try std.Thread.spawn(.{}, predictLoop, .{s});
        defer {
            s.wake_predictor.set(s.io);
            predictor.join();
            for (&s.slots) |*slot| _ = slot.evict(s.until(now() + operation_ns));
        }
        if (s.stopping()) {
            s.requestStop();
            return error.Stopped;
        }
        s.initialized.set(s.io);
        log.info("[dense-ne] warmed: {d} layers on Neural Engine; key={d:.3}s check={d:.3}s plan={d:.3}s load={d:.3}s build={d:.3}s\n", .{
            layers, times.key, times.check, times.plan, times.load, times.build,
        });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        while (true) {
            s.waitForWork(&s.wake_loader);
            if (s.stop.load(.acquire)) break;
            if (s.draining.load(.acquire) == slot_count) {
                s.releaseSlots();
                continue;
            }
            const first = s.wanted.load(.acquire);
            if (first == layers or s.stopping() or s.load_state.load(.acquire) != .active) continue;
            for (0..s.slots.len) |ahead| {
                if (s.wanted.load(.acquire) != first or s.stopping()) break;
                const i = first + ahead;
                if (i >= s.window_end.load(.acquire)) break;
                const slot = &s.slots[i % s.slots.len];
                // The window head was submitted by want(). Read-ahead is
                // submitted here, not while another URL occupies the loader.
                const start_ns = if (ahead == 0) s.submitted_ns.load(.acquire) else now();
                var ctl = s.until(start_ns + operation_ns);
                ctl.poll = pollLoad;
                s.load_cancelled = false;
                const tag = slot.tag.load(.acquire);
                if (tag == 1 or tag == i + 2 or !slot.evict(ctl)) continue;
                if (!s.load_cancelled and !s.stopping() and s.wanted.load(.acquire) != layers and now() < ctl.deadline_ns) {
                    if (layerPath(&buf, root, i)) |path| {
                        slot.model = c.dn_load(ctl, path.ptr);
                    } else |_| {}
                }
                if (!s.publishLoad(i, now() - start_ns)) break;
            }
        }
    }

    fn publishLoad(s: *Service, i: usize, elapsed: u64) bool {
        defer logOperation("load", i, elapsed);
        if (s.load_cancelled or s.stopping() or s.wanted.load(.acquire) == layers) return false;
        const slot = &s.slots[i % slot_count];
        defer s.changed.set(s.io);
        if (slot.model == null or elapsed >= operation_ns) {
            s.load_elapsed = elapsed;
            _ = s.load_state.cmpxchgStrong(.active, if (elapsed >= operation_ns) .timeout else .failed, .release, .monotonic);
            return false;
        }
        slot.tag.store(i + 2, .release);
        return true;
    }

    fn releaseSlots(s: *Service) void {
        // The predictor returned even an abandoned lease before handing
        // us the slots. No new window until the last acknowledgement.
        for (&s.slots, 0..) |*slot, index| {
            const evicted = slot.evict(s.until(now() + operation_ns));
            std.debug.assert(evicted);
            s.draining.store(slot_count - index - 1, .release);
            s.changed.set(s.io);
        }
    }

    fn releaseBuffers(s: *Service, buffers: *?*anyopaque) void {
        if (s.draining.load(.acquire) != returning_lease or s.job.state.load(.acquire) != .idle) return;
        s.draining.store(releasing_buffers, .release);
        if (buffers.*) |b| c.dn_release(s.until(now() + operation_ns), b);
        buffers.* = null;
        s.draining.store(slot_count, .release);
        s.wake_loader.set(s.io);
        s.changed.set(s.io);
    }

    fn predictLoop(s: *Service) void {
        var buffers: ?*anyopaque = null;
        defer if (buffers) |b| c.dn_release(s.until(now() + operation_ns), b);
        const job = &s.job;
        while (true) {
            s.waitForWork(&s.wake_predictor);
            const state = job.state.load(.acquire);
            if (state == .running or state == .abandoned) {
                const i = job.layer;
                const slot = &s.slots[i % s.slots.len];
                var answer: Answer = .failed;
                var ctl = s.until(job.deadline);
                ctl.poll = pollPrediction;
                if (state == .running and !s.stopping()) {
                    if (buffers == null) buffers = c.dn_buffers(ctl);
                    if (buffers) |b| {
                        if (!s.stopping()) answer = job.predict(ctl, b, slot.model.?, s.bounds[i]);
                    }
                }
                // A detached Core ML call can still be writing this backing.
                if (answer == .failed) {
                    if (buffers) |b| c.dn_release(ctl, b);
                    buffers = null;
                }
                _ = mlx.mlx_array_free(job.input);
                slot.tag.store(i + 2, .release);
                s.wake_loader.set(s.io);
                job.publish(answer);
                s.changed.set(s.io);
            }
            s.releaseBuffers(&buffers);
            if (s.stop.load(.acquire)) {
                // end() may have abandoned a new job just as we finished
                // the previous one. Drain that lease before loader teardown.
                if (job.state.load(.acquire) == .abandoned) {
                    _ = mlx.mlx_array_free(job.input);
                    s.slots[job.layer % s.slots.len].tag.store(job.layer + 2, .release);
                    job.publish(.failed);
                }
                break;
            }
        }
    }

    fn want(s: *Service, first: usize) void {
        if (first != layers) s.submitted_ns.store(now(), .release);
        s.wanted.store(first, .release);
        s.wake_loader.set(s.io);
    }
};

const Counts = struct {
    engine: usize = 0,
    guard: usize = 0,
    errors: usize = 0,
    late: usize = 0,
    short: usize = 0,
    // Only count injected outcomes observed after a successful submission,
    // not e.g. a missing slot that independently incremented "late".
    injected: if (builtin.is_test) usize else void = if (builtin.is_test) 0 else {},
};

// The namespace for a NEW prompt. Keep the decision on its KV even if
// the breaker trips before a (possibly deferred) commit.
pub fn engineCache(service: ?*Service) bool {
    const s = service orelse return false;
    return s.ready.load(.acquire) and !disabled();
}

pub fn cacheAllowed(dense_prefix: bool) bool {
    return !dense_prefix or !disabled();
}

pub const Prompt = struct {
    service: ?*Service = null,
    pending: bool = false,
    counts: Counts = .{},

    pub fn canBegin(service: ?*Service) bool {
        const s = service orelse return false;
        return s.ready.load(.acquire) and !s.stopping();
    }

    pub fn begin(service: ?*Service, prefix: usize) Prompt {
        if (prefix < min_rows or !canBegin(service)) return .{};
        const s = service.?;
        // Prefills are serialized by the inference thread. A boundary
        // admission must queue, not silently choose another arithmetic path.
        std.debug.assert(!s.claimed.load(.acquire));
        s.claimed.store(true, .release);
        return .{ .service = s };
    }

    // Keep teardown asynchronous, but never let a new load or prediction
    // queue behind it. Bound each step independently: three healthy slot
    // releases need not fit in the time allowed for one. No new work can
    // extend this countdown. A cancelled waiter leaves the workers to it.
    fn awaitDrain(self: *Prompt) bool {
        const s = self.service.?;
        var left = s.draining.load(.acquire);
        if (left == 0) return true;
        const started = now();
        defer logWait(0, "previous prompt release", started);
        var step = started;
        while (left != 0) {
            if (self.cancelled() or disabled()) return false;
            const elapsed = now() - step;
            const remaining = s.draining.load(.acquire);
            if (remaining != left) {
                left = remaining;
                step = now();
                continue;
            }
            if (elapsed >= operation_ns) {
                disable(.load_timeout, "previous prompt release", elapsed);
                return false;
            }
            pause(s.io, &s.changed, operation_ns - elapsed);
            if (builtin.is_test) s.testStep();
        }
        return true;
    }

    fn checkLoad(s: *Service, state: Service.LoadState) void {
        switch (state) {
            .failed, .timeout => disable(if (state == .timeout) .load_timeout else .load, "layer model", s.load_elapsed),
            .active, .idle => {},
        }
    }

    fn failed(self: *Prompt) bool {
        const s = self.service.?;
        checkLoad(s, s.load_state.load(.acquire));
        return disabled();
    }

    // Only prefetch models this chunk will demand. In particular no
    // speculative wrap to a next chunk (or unread last layer) can fail
    // after a successful prompt has already committed.
    pub fn startChunk(self: *Prompt, rows: usize, limit: usize) void {
        const s = self.service.?;
        if (rows < min_rows or s.stopping()) return;
        if (s.load_state.load(.acquire) == .idle) {
            if (!self.awaitDrain()) return;
            s.load_state.store(.active, .release);
        }
        s.window_end.store(limit, .release);
        s.want(0);
    }

    pub fn end(self: *Prompt) void {
        const s = self.service orelse return;
        if (self.pending) {
            if (s.job.take()) |answer| answer.discard();
        }
        const state = s.load_state.swap(.idle, .acq_rel);
        if (state != .idle) {
            s.want(layers);
            s.draining.store(Service.returning_lease, .release);
            s.wake_predictor.set(s.io);
            checkLoad(s, state);
        }
        s.claimed.store(false, .release);
        self.service = null;
        const n = self.counts;
        if (builtin.is_test) test_counts = n;
        log.info("[dense-ne] prompt layer-chunks: engine={d} gpu={d} guard={d} error={d} late={d} short={d}\n", .{
            n.engine, n.guard + n.errors + n.late + n.short, n.guard, n.errors, n.late, n.short,
        });
    }

    fn cancelled(self: *Prompt) bool {
        // Client disconnects belong to the chunk boundary in generate.zig.
        return self.service.?.stop.load(.acquire) or server_stop.load(.acquire);
    }

    fn fallback(self: *Prompt) bool {
        // Count the bound once, not every remaining GPU layer.
        const reason = failure.load(.acquire);
        if (self.counts.late == 0 and (reason == .prediction_timeout or reason == .load_timeout))
            self.counts.late += 1
        else
            self.counts.errors += 1;
        return false;
    }

    fn invalidInput(self: *Prompt) bool {
        disable(.prediction, "cannot prepare layer input", 0);
        return self.fallback();
    }

    fn logWait(layer: usize, stage: []const u8, start_ns: u64) void {
        if (!log.isDebug()) return;
        const elapsed = now() - start_ns;
        if (elapsed > std.time.ns_per_ms)
            log.debug("[dense-ne] layer {d} waited {d:.3} ms for {s}\n", .{ layer, milliseconds(elapsed), stage });
    }

    // Wait for both the requested tag and the previous lease (including
    // abandonment after cancellation). Re-point the window on a skipped
    // final layer or layer-cap wrap. Never borrow an adjacent slot.
    fn acquire(self: *Prompt, layer: usize) !?*Slot {
        const s = self.service.?;
        if (s.wanted.load(.acquire) != layer) s.want(layer);
        const slot = &s.slots[layer % s.slots.len];
        const submitted = s.submitted_ns.load(.acquire);
        const start_ns = now();
        defer logWait(layer, "model", start_ns);
        while (true) {
            if (self.cancelled()) return error.Cancelled;
            if (self.failed()) return null;
            // A timely publication stays valid if the waiter was descheduled.
            if (s.job.state.load(.acquire) == .idle and
                slot.tag.cmpxchgStrong(layer + 2, 1, .acq_rel, .acquire) == null)
            {
                if (slot.model != null) return slot;
                slot.tag.store(layer + 2, .release);
                disable(.load, "empty model", now() - start_ns);
                return null;
            }
            const elapsed = now() - submitted;
            if (elapsed >= operation_ns) {
                disable(.load_timeout, "waiting for layer model", elapsed);
                return null;
            }
            pause(s.io, &s.changed, operation_ns - elapsed);
            if (builtin.is_test) s.testStep();
        }
    }

    pub fn submit(self: *Prompt, layer: usize, input: Array) !bool {
        if (self.cancelled()) return error.Cancelled;
        if (self.failed()) return self.fallback();
        const shape = mlx.getShape(input);
        if (layer >= layers or shape.len != 3 or shape[0] != 1 or shape[2] != hidden or shape[1] > width) return self.invalidInput();
        if (shape[1] < min_rows) {
            self.counts.short += 1;
            return false;
        }
        const s = self.service.?;
        defer if (layer + 1 < s.window_end.load(.acquire)) s.want(layer + 1);
        // First cut: materialize the dense branch's own pre-FF norm, not
        // the router input or the separately normalized expert activation.
        try mlx.check(mlx.mlx_array_eval(input));
        const stride = mlx.mlx_array_strides(input);
        if (stride[1] != hidden or stride[2] != 1) return self.invalidInput();
        const source = halfData(input) orelse return self.invalidInput();
        const slot = try self.acquire(layer) orelse return self.fallback();
        const job = &s.job;
        const had_error = mlx.errorPending();
        job.input = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&job.input, input) != 0) {
            _ = mlx.mlx_array_free(job.input);
            mlx.dropLatchedErrorUnless(had_error);
            slot.tag.store(layer + 2, .release);
            return self.invalidInput();
        }
        job.layer = layer;
        job.rows = @intCast(shape[1]);
        job.dtype = mlx.mlx_array_dtype(input);
        job.source = source;
        if (builtin.is_test) job.fault = test_fault;
        self.pending = true;
        job.deadline = now() + operation_ns;
        if (builtin.is_test and job.fault == .late) job.deadline -= operation_ns;
        job.state.store(.running, .release);
        s.wake_predictor.set(s.io);
        return true;
    }

    fn awaitAnswer(self: *Prompt) !?c.DN_Output {
        const s = self.service.?;
        const job = &s.job;
        const start_ns = now();
        defer logWait(job.layer, "prediction", start_ns);
        defer self.pending = false;
        while (job.state.load(.acquire) == .running) {
            const t = now();
            if (self.cancelled() or self.failed() or t >= job.deadline) break;
            pause(s.io, &s.changed, job.deadline - t);
            if (builtin.is_test) s.testStep();
        }
        const answer: Answer = job.take() orelse .timeout;
        if (self.cancelled() or self.failed()) {
            answer.discard();
            if (self.cancelled()) return error.Cancelled;
            _ = self.fallback();
            return null;
        }
        if (builtin.is_test and ((answer == .failed and job.fault == .failed) or
            (answer == .timeout and job.fault == .late) or
            (answer == .guard and job.fault == .guard))) self.counts.injected += 1;
        switch (answer) {
            .timeout, .failed => {
                disable(if (answer == .timeout) .prediction_timeout else .prediction, "layer prediction", now() + operation_ns - job.deadline);
                _ = self.fallback();
            },
            .guard => self.counts.guard += 1,
            .ready => |result| return result,
        }
        return null;
    }

    pub fn resolve(self: *Prompt, experts: Array, stream: mlx.mlx_stream) !?Array {
        // Second cut: experts overlap the prediction but cannot veto it.
        try mlx.check(mlx.mlx_array_eval(experts));
        const output = try self.awaitAnswer() orelse return null;
        const job = &self.service.?.job;
        const had_error = mlx.errorPending();
        const y = unpack(output, job.rows, job.dtype, job.layer, stream) catch {
            mlx.dropLatchedErrorUnless(had_error);
            disable(.prediction, "cannot unpack layer output", now() + operation_ns - job.deadline);
            _ = self.fallback();
            return null;
        };
        self.counts.engine += 1;
        return y;
    }
};

test "dense ne padding is channel-major, zero only beyond the real rows" {
    const t = std.testing;
    const input = try t.allocator.alloc(u16, width * hidden);
    defer t.allocator.free(input);
    const dst = try t.allocator.alloc(f16, width * hidden);
    defer t.allocator.free(dst);
    for (input, 0..) |*x, i| x.* = @intCast(0x3900 + (i * 13 + i / hidden) % 512);
    for ([_]usize{ 640, 1027, 2047, 2048 }, [_]bool{ true, false, true, true }) |rows, bf| {
        packInput(dst.ptr, input.ptr, rows, bf);
        for (0..hidden) |col| {
            for (0..rows) |i| {
                const expected: f16 = @floatCast(expand(input[i * hidden + col], bf));
                if (dst[col * width + i] != expected) return error.WrongTranspose;
            }
            for (dst[col * width + rows ..][0 .. width - rows]) |x| if (x != 0) return error.NonzeroPadding;
        }
    }
}

test "dense ne guard catches silent cuts of gate, up, product and down" {
    // All channels equal: v = 8, s1 = s2 = 4K. A row of ones against
    // either constant vector exceeds 32768, even though its clipped sum
    // would still look finite. Put it at the very last real token.
    var stats: [8 * width]f16 = @splat(0);
    @memset(stats[width..][0..width], 16384);
    @memset(stats[5 * width ..][0..width], 16384);
    const last = 1023;
    for (0..3) |which| {
        const k: f64 = if (which == 2) inner else hidden;
        const start: usize = if (which == 2) last + 4 * width else last;
        const m: f16 = if (which == 2) 16 else 12;
        try std.testing.expect(@as(f64, m) * k >= 32768);
        stats[start] = m;
        stats[start + width] = 8 / m;
        stats[start + 2 * width] = @floatCast(4 * k);
        stats[start + 3 * width] = @floatCast(4 * k);
        var bounds: Bounds = @splat(.{});
        bounds[which] = .{ .largest = 1, .length = @sqrt(k) };
        try std.testing.expect(!overGuard(&stats, last, bounds));
        try std.testing.expect(overGuard(&stats, last + 1, bounds));
    }
    stats[last + 4 * width] = 65504;
    stats[last + 5 * width] = 0x1p-13;
    stats[last + 6 * width] = 4;
    stats[last + 7 * width] = 4;
    try std.testing.expect(overGuard(&stats, last + 1, @splat(.{})));
    for (0..8) |ch| {
        const pos = ch * width + 1;
        const saved = stats[pos];
        for ([_]f16{ std.math.nan(f16), std.math.inf(f16), -1 }) |bad| {
            stats[pos] = bad;
            try std.testing.expect(!overGuard(&stats, 1, @splat(.{})));
            try std.testing.expect(overGuard(&stats, 2, @splat(.{})));
        }
        stats[pos] = saved;
    }
}

test "dense ne scaled rows keep nibble order and bounds across streamed pieces" {
    const words: [16]u32 = @splat(0x76543210);
    const scales = [_]u16{ 0x3c00, 0x3800, 0x3800, 0x3800 };
    const bias: [4]u16 = @splat(0xbc00);
    var prod = Producer{
        .src = .{ .words = &words, .scales = &scales, .offsets = &bias, .bf = false, .cols = 64, .group = 32 },
        .factor = 2,
    };
    var out: [128]f16 = undefined;
    try std.testing.expectEqual(64, Producer.fill(&prod, 0, &out, 64));
    try std.testing.expectEqual(192, Producer.fill(&prod, 64, &out[32], 192));
    var squares: f64 = 0;
    for (out, 0..) |v, i| {
        const nibble: f64 = @floatFromInt(i % 8);
        const expected = (if (i < 32) nibble * 2 else nibble) - 2;
        try std.testing.expectEqual(expected, @as(f64, v));
        if (i < 64) squares += expected * expected;
    }
    try std.testing.expectEqual(@as(f64, 12), prod.maxima.largest);
    try std.testing.expectEqual(@sqrt(squares), prod.maxima.length);
}

test "dense ne late publication cannot be consumed by the next prompt" {
    var job = Job{ .layer = 0 };
    job.state.store(.running, .release);
    try std.testing.expect(job.take() == null);
    try std.testing.expectEqual(State.abandoned, job.state.load(.acquire));
    job.publish(.guard);
    try std.testing.expectEqual(State.idle, job.state.load(.acquire));
    // Even when the GPU finishes last, publication past the deadline
    // (zero here) must be reported as a timeout, not a guard or success.
    job.state.store(.running, .release);
    job.publish(.guard);
    try std.testing.expect(job.take().? == .timeout);
    var s = Service{ .io = std.testing.io };
    s.ready.store(true, .release);
    var first = Prompt.begin(&s, width);
    defer first.end();
    try std.testing.expect(first.service == &s);
    try std.testing.expect(s.claimed.load(.acquire));
    try std.testing.expectEqual(State.idle, job.state.load(.acquire));
}

pub fn resetForTest() void {
    if (!builtin.is_test) @compileError("test only");
    failure.store(.none, .release);
    server_stop.store(false, .release);
    test_fault = .none;
}

const TestWorker = struct {
    fn load(s: *Service) void {
        const i = s.wanted.load(.acquire);
        const slot = &s.slots[i % s.slots.len];
        slot.model = s; // opaque lease; never passed to Core ML
        _ = s.publishLoad(i, now() - s.submitted_ns.load(.acquire));
    }

    fn release(s: *Service) void {
        var buffers: ?*anyopaque = null;
        s.releaseBuffers(&buffers);
        // A synthetic model is not a retained Core ML object.
        for (&s.slots) |*slot| slot.model = null;
        s.releaseSlots();
    }

    fn complete(s: *Service) void {
        // Only the engine is synthetic. Use the real submission, publication,
        // output lease and MLX unpack, including the two scale factors.
        const job = &s.job;
        const answer: Answer = if (job.fault == .guard)
            job.predict(s.control(), s, s, @splat(.{}))
        else blk: {
            var out: c.DN_Output = undefined;
            if (c.dn_test_output(&out) == 0) break :blk .failed;
            break :blk .{ .ready = out };
        };
        _ = mlx.mlx_array_free(job.input);
        s.slots[job.layer % s.slots.len].tag.store(job.layer + 2, .release);
        job.publish(answer);
    }

    fn initialized(s: *Service) void {
        std.debug.assert(!Prompt.canBegin(s));
        s.initialized.set(s.io);
    }
};

test "dense ne a new prompt submits nothing until the previous pool and slots are released" {
    defer resetForTest();
    const t = std.testing;
    try t.expectEqual(2 * std.time.ns_per_s, operation_ns);
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    var first = Prompt.begin(&s, width);
    first.startChunk(width, layers);
    first.end();
    try t.expectEqual(Service.returning_lease, s.draining.load(.acquire));
    const Steps = struct {
        fn buffers(service: *Service) void {
            std.debug.assert(service.wanted.load(.acquire) == layers);
            var pool: ?*anyopaque = null;
            service.releaseBuffers(&pool);
            service.after_wait = slots;
        }

        fn slots(service: *Service) void {
            std.debug.assert(service.wanted.load(.acquire) == layers);
            std.debug.assert(service.draining.load(.acquire) == Service.slot_count);
            service.releaseSlots();
        }
    };
    var next = Prompt.begin(&s, width);
    defer next.end();
    s.after_wait = Steps.buffers;
    next.startChunk(width, layers);
    try t.expect(s.after_wait == null and s.draining.load(.acquire) == 0);
    try t.expect(s.wanted.load(.acquire) == 0 and !disabled());
}

test "dense ne waits for a model at its turn and consumes a prediction after the experts" {
    defer resetForTest();
    const t = std.testing;
    const stream = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const data = try t.allocator.alloc(f16, hidden * min_rows);
    defer t.allocator.free(data);
    @memset(data, 0);
    const input = mlx.mlx_array_new_data(data.ptr, &.{ 1, min_rows, hidden }, 3, .float16);
    defer _ = mlx.mlx_array_free(input);
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    const layer = 2;
    var prompt = Prompt.begin(&s, min_rows);
    defer prompt.end();
    prompt.startChunk(min_rows, layers - 1);
    s.after_wait = TestWorker.load;
    try t.expect(try prompt.submit(layer, input));
    try t.expect(s.after_wait == null);
    s.after_wait = TestWorker.complete;
    const result = try prompt.resolve(input, stream) orelse return error.ExpectedPrediction;
    defer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_array_eval(result));
    const y = mlx.mlx_array_data_float16(result) orelse return error.MissingOutput;
    try t.expectEqual(@as(f16, 0.125), y[0]);
    try t.expect(s.after_wait == null and prompt.counts.engine == 1 and prompt.counts.late == 0);
}

test "dense ne repeated range guards never exclude a later prompt" {
    defer resetForTest();
    const t = std.testing;
    const stream = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const data = try t.allocator.alloc(f16, hidden * min_rows);
    defer t.allocator.free(data);
    @memset(data, 0);
    const input = mlx.mlx_array_new_data(data.ptr, &.{ 1, min_rows, hidden }, 3, .float16);
    defer _ = mlx.mlx_array_free(input);
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    for (0..5) |turn| {
        var prompt = Prompt.begin(&s, min_rows);
        defer prompt.end();
        test_fault = if (turn < 4) .guard else .none;
        if (turn != 0) s.after_wait = TestWorker.release;
        prompt.startChunk(min_rows, layers);
        TestWorker.load(&s);
        try t.expect(try prompt.submit(0, input));
        TestWorker.complete(&s);
        const y = try prompt.resolve(input, stream);
        defer if (y) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try t.expectEqual(turn == 4, y != null);
        try t.expectEqual(@as(usize, @intFromBool(turn < 4)), prompt.counts.guard);
        try t.expect(!disabled());
    }
}

// Also used by the scheduler's RAM restore test. No mock policy flag:
// expire a running call at the same second cut as a real prompt.
pub fn testPredictionTimeout(s: *Service) !void {
    var p = Prompt.begin(s, width);
    defer p.end();
    try std.testing.expect(p.service != null);
    s.job.layer = 0;
    s.job.deadline = now();
    s.job.state.store(.running, .release);
    p.pending = true;
    try std.testing.expect(try p.awaitAnswer() == null);
    try std.testing.expectEqual(Failure.prediction_timeout, failure.load(.acquire));
    try std.testing.expect(p.counts.late == 1 and p.counts.errors == 0);
    try std.testing.expectEqual(State.abandoned, s.job.state.load(.acquire));
    s.job.publish(.failed);
    try std.testing.expectEqual(State.idle, s.job.state.load(.acquire));
}

test "dense ne a load deadline and a prediction error each close admission until restart" {
    defer resetForTest();
    const t = std.testing;
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    {
        var p = Prompt.begin(&s, width);
        defer p.end();
        s.wanted.store(0, .release); // already submitted at uptime zero
        try t.expect(try p.acquire(0) == null);
        try t.expectEqual(Failure.load_timeout, failure.load(.acquire));
        try t.expect(!Prompt.canBegin(&s));
    }
    resetForTest();
    var p = Prompt.begin(&s, width);
    defer p.end();
    s.job.layer = 0;
    s.job.deadline = now() + operation_ns;
    s.job.state.store(.running, .release);
    s.job.publish(.failed);
    p.pending = true;
    try t.expect(try p.awaitAnswer() == null);
    try t.expect(p.counts.errors == 1 and p.counts.late == 0);
    try t.expectEqual(Failure.prediction, failure.load(.acquire));
    try t.expect(!Prompt.canBegin(&s));
    var other = Service{ .io = t.io };
    other.ready.store(true, .release);
    try t.expect(!Prompt.canBegin(&other));
}

test "dense ne debug totals cover worker publication including a timed out prefetch" {
    defer resetForTest();
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(t.io, &root_buf)];
    var path: [std.fs.max_path_bytes]u8 = undefined;
    try log.openFile(try std.fmt.bufPrint(&path, "{s}/engine.log", .{root}), 0);
    defer log.closeFile();
    const level: log.Level = if (log.isDebug()) .debug else if (log.enabled(.info)) .info else if (log.enabled(.warn)) .warn else .err;
    defer log.setLevel(level);
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    var p = Prompt.begin(&s, width);
    defer p.end();
    p.startChunk(width, layers);
    log.setLevel(.info);
    TestWorker.load(&s);
    log.setLevel(.debug);
    s.job.layer = 0;
    s.job.deadline = now() + operation_ns;
    s.job.state.store(.running, .release);
    s.job.publish(.guard);
    try t.expect(s.job.take().? == .guard);
    s.slots[1].model = &s;
    try t.expect(!s.publishLoad(1, operation_ns));
    try t.expect(try p.acquire(1) == null);
    try t.expectEqual(Failure.load_timeout, failure.load(.acquire));
    var buf: [4096]u8 = undefined;
    const lines = try tmp.dir.readFile(t.io, "engine.log", &buf);
    try t.expectEqual(2, std.mem.count(u8, lines, " elapsed_ns="));
    try t.expect(std.mem.indexOf(u8, lines, "[dense-ne] prediction layer=0 elapsed_ns=") != null);
    try t.expect(std.mem.indexOf(u8, lines, "[dense-ne] load layer=1 elapsed_ns=2000000000") != null);
}

test "dense ne unload and server stop interrupt waits without tripping the breaker" {
    defer resetForTest();
    const t = std.testing;
    const Stop = struct {
        fn shutdown(_: *Service) void {
            server_stop.store(true, .release);
        }
    };
    var s = Service{ .io = t.io };
    s.ready.store(true, .release);
    var p = Prompt.begin(&s, width);
    defer p.end();
    s.after_wait = Stop.shutdown;
    s.job.layer = 0;
    s.job.deadline = now() + operation_ns;
    s.job.state.store(.running, .release);
    p.pending = true;
    try t.expectError(error.Cancelled, p.awaitAnswer());
    try t.expectEqual(State.abandoned, s.job.state.load(.acquire));
    server_stop.store(false, .release);
    s.after_wait = Service.requestStop;
    try t.expectError(error.Cancelled, p.acquire(0));
    try t.expect(!disabled());
    var releasing = Service{ .io = t.io, .after_wait = Stop.shutdown };
    releasing.ready.store(true, .release);
    releasing.draining.store(Service.slot_count, .release);
    var waiting = Prompt.begin(&releasing, width);
    waiting.startChunk(width, layers);
    waiting.end();
    try t.expect(server_stop.load(.acquire) and !disabled());
    try t.expectEqual(Service.slot_count, releasing.draining.load(.acquire));
    try t.expectEqual(layers, releasing.wanted.load(.acquire));
    server_stop.store(false, .release);
    var boot = Service{ .io = t.io, .startup_deadline = now() + startup_ns, .after_wait = Stop.shutdown };
    boot.awaitStartup(now());
    try t.expect(boot.stop.load(.acquire) and !disabled());
}

test "dense ne a rebuild extends the admission and Core ML deadline from the same start" {
    const t = std.testing;
    defer resetForTest();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const start_ns = now();
    var s = Service{ .io = t.io, .startup_deadline = start_ns + startup_ns };
    try t.expectEqual(start_ns + 60 * std.time.ns_per_s, s.control().deadline_ns);
    try t.expect(try installedOrRebuild(&s, tmp.dir, @splat(1)) == null);
    try t.expectEqual(start_ns + 300 * std.time.ns_per_s, s.control().deadline_ns);
    // Publish exactly at the old cutoff, without waiting a minute.
    s.startup_deadline = now();
    s.initialized.set(t.io);
    s.awaitStartup(start_ns);
    try t.expect(Prompt.canBegin(&s) and !disabled());
    var cached = Service{ .io = t.io, .startup_deadline = s.startup_deadline };
    cached.initialized.set(t.io);
    cached.awaitStartup(start_ns);
    try t.expect(!Prompt.canBegin(&cached) and disabled());
}

test "dense ne startup admits only after publication and ignores late success" {
    defer resetForTest();
    const t = std.testing;
    const start_ns = now();
    var s = Service{ .io = t.io, .startup_deadline = start_ns + startup_ns, .after_wait = TestWorker.initialized };
    try t.expect(!Prompt.canBegin(&s));
    s.awaitStartup(start_ns);
    try t.expect(s.after_wait == null and Prompt.canBegin(&s));
    var p = Prompt.begin(&s, width);
    try t.expect(p.service == &s);
    p.end();

    var late = Service{ .io = t.io, .startup_deadline = now() };
    late.awaitStartup(start_ns);
    try t.expect(disabled() and late.stop.load(.acquire));
    late.initialized.set(t.io);
    try t.expect(!Prompt.canBegin(&late) and !engineCache(&late));
    try t.expect(!Prompt.canBegin(&s));
    resetForTest();
    var failed = Service{ .io = t.io, .startup_deadline = now() + startup_ns, .startup_error = error.Unsupported };
    failed.initialized.set(t.io);
    failed.awaitStartup(now());
    try t.expect(disabled() and !Prompt.canBegin(&failed));
}

pub fn testModelPath() ![]const u8 {
    var probe = Service{ .io = std.testing.io };
    if (c.dn_available(probe.control()) == 0) {
        std.debug.print("dense ne: no available Neural Engine; skipping\n", .{});
        return error.SkipZigTest;
    }
    const path = std.c.getenv("DENSE_NE_TEST_MODEL") orelse {
        std.debug.print("dense ne: set DENSE_NE_TEST_MODEL to the Gemma 4 26B-A4B 4-bit checkpoint; skipping\n", .{});
        return error.SkipZigTest;
    };
    return std.mem.span(path);
}

// These probes use only the ordinary installed URL. Do not copy a model
// into a temporary test directory: that would create another OS cache.
pub fn testPredictions(s: *Service) !void {
    const t = std.testing;
    var path: [std.fs.max_path_bytes]u8 = undefined;
    var root: [std.fs.max_path_bytes]u8 = undefined;
    // Layer zero's unit divisor would hide a missing rescale, and equal
    // factors wouldn't distinguish using the gate scale twice.
    const layer = 2;
    comptime std.debug.assert(factors[layer][0] != factors[layer][1]);
    const file = try layerPath(&path, try rootPath(&root), layer);
    try t.expect(c.dn_plan(s.control(), file.ptr) == 1);
    try t.expect(c.dn_test_cpu_step(s.control(), file.ptr) == 0);
    const model = c.dn_load(s.control(), file.ptr) orelse return error.LoadFailed;
    defer c.dn_release(s.control(), model);
    const buffers = c.dn_buffers(s.control()) orelse return error.NoBuffers;
    defer c.dn_release(s.control(), buffers);
    const input = try t.allocator.alloc(u16, hidden * width);
    defer t.allocator.free(input);
    for (input, 0..) |*x, i| {
        const sign: u16 = if (i % 7 < 3) 0x8000 else 0;
        x.* = sign | @as(u16, @intCast(0x3000 + i % 1024));
    }
    const rows = 1027;
    var job = Job{ .source = input.ptr, .dtype = .float16, .rows = width };
    const full = job.predict(s.control(), buffers, model, s.bounds[layer]);
    defer full.discard();
    try t.expect(full == .ready);
    job.rows = rows;
    const padded = job.predict(s.control(), buffers, model, s.bounds[layer]);
    var transferred = false;
    defer if (!transferred) padded.discard();
    try t.expect(padded == .ready);
    const a: [*]const u16 = @ptrCast(@alignCast(full.ready.data.?));
    const b: [*]const u16 = @ptrCast(@alignCast(padded.ready.data.?));
    var nonzero = false;
    for (0..hidden) |col| {
        const begin = col * width;
        try t.expectEqualSlices(u16, a[begin..][0..rows], b[begin..][0..rows]);
        for (b[begin..][0..rows]) |bits| nonzero = nonzero or bits & 0x7fff != 0;
    }
    try t.expect(nonzero);

    // Transfer the padded lease to MLX, then reuse the pool below while
    // this graph is still lazy. Its real rows must still match the full run.
    const stream = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    transferred = true;
    const y = try unpack(padded.ready, rows, .float16, layer, stream);
    defer _ = mlx.mlx_array_free(y);
    try t.expectEqualSlices(c_int, &.{ 1, rows, hidden }, mlx.getShape(y));

    // Align x with a real deployed row. Its reference dot is well over
    // the engine's silent clipping point. Test each convolution separately.
    for (0..2) |which| {
        var prod = Producer{ .src = s.weights[layer][which], .factor = @floatFromInt(factors[layer][which]) };
        var row: [hidden]f16 = undefined;
        try t.expectEqual(@sizeOf(@TypeOf(row)), Producer.fill(&prod, 0, &row, @sizeOf(@TypeOf(row))));
        var l1: f64 = 0;
        for (row) |v| l1 += @abs(@as(f64, v));
        try t.expect(l1 > 1);
        const scale: f16 = @floatCast(40960 / l1);
        for (row, input[0..hidden]) |v, *x| x.* = @bitCast(if (v < 0) -scale else scale);
        const cut = job.predict(s.control(), buffers, model, s.bounds[layer]);
        defer cut.discard();
        try t.expect(cut == .guard);
    }
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_contiguous(&flat, y, false, stream));
    try mlx.check(mlx.mlx_array_eval(flat));
    const got = mlx.mlx_array_data_float16(flat) orelse return error.MissingOutput;
    const divisor: f32 = @floatFromInt(@as(u32, factors[layer][0]) * factors[layer][1]);
    for (0..rows) |tkn| {
        for (0..hidden) |col| {
            const raw: f16 = @bitCast(a[col * width + tkn]);
            const expected: f16 = @floatCast(@as(f32, raw) / divisor);
            if (got[tkn * hidden + col] != expected) return error.WrongDenseOutput;
        }
    }
}

test "dense ne incomplete, stale or damaged installations are not published" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, folder, .fromMode(0o700));
    const cache = try tmp.dir.openDir(io, folder, .{ .iterate = true });
    defer cache.close(io);
    const stop = Atomic(bool).init(false);
    var tree: Tree = .{};
    for (0..layers) |i| {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "layer-{d}.mlmodelc", .{i});
        try cache.createDir(io, name, .fromMode(0o700));
        const dir = try cache.openDir(io, name, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = "weights", .data = "0123456789" });
        try tree.layer(io, cache, i, &stop);
    }
    // A cold publish and warm check using the same wrong digest could
    // agree while needlessly invalidating every existing v1 installation.
    var original: Digest = @splat(0);
    for (0..layers) |i| {
        var buf: [64]u8 = undefined;
        const data = try std.fmt.bufPrint(&buf, "layer-{d}.mlmodelc/weights\x000123456789", .{i});
        var digest: Digest = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
        for (&original, digest) |*byte, v| byte.* ^= v;
    }
    try t.expectEqualSlices(u8, &original, &tree.hash);
    const key: Digest = @splat(1);
    var m = Manifest{
        .key = key,
        .bounds = @splat(@splat(.{})),
        .contents = tree.hash,
        .checksum = undefined,
    };
    m.checksum = m.digest();
    try cache.writeFile(io, .{ .sub_path = "pending", .data = std.mem.asBytes(&m) });
    try t.expectError(error.FileNotFound, readInstalled(io, tmp.dir, key, &stop));
    try cache.deleteFile(io, "pending");
    try publish(io, cache, &m);
    _ = try readInstalled(io, tmp.dir, key, &stop);
    try t.expectError(error.StaleCache, readInstalled(io, tmp.dir, @splat(2), &stop));
    var s = Service{ .io = io, .startup_deadline = now() + startup_ns };
    try t.expect(try installedOrRebuild(&s, tmp.dir, key) != null);
    try t.expectEqual(s.startup_deadline, s.startupDeadline());
    try t.expect(try installedOrRebuild(&s, tmp.dir, @splat(2)) == null);
    try t.expect(s.startupDeadline() > s.startup_deadline);
    try cache.writeFile(io, .{ .sub_path = "unexpected", .data = "changed" });
    try t.expectError(error.InvalidCache, readInstalled(io, tmp.dir, key, &stop));
    try cache.deleteFile(io, "unexpected");
    const path = "layer-21.mlmodelc/weights";
    for ([_][]const u8{ "01234X6789", "01234" }) |bad| {
        try cache.writeFile(io, .{ .sub_path = path, .data = bad });
        try t.expectError(error.InvalidCache, readInstalled(io, tmp.dir, key, &stop));
    }
    try cache.deleteFile(io, path);
    try t.expectError(error.InvalidCache, readInstalled(io, tmp.dir, key, &stop));
    try cache.writeFile(io, .{ .sub_path = path, .data = "0123456789" });
    _ = try readInstalled(io, tmp.dir, key, &stop);
    m.bounds[0][1].largest = 4;
    try cache.writeFile(io, .{ .sub_path = "manifest", .data = std.mem.asBytes(&m) });
    try t.expectError(error.InvalidCache, readInstalled(io, tmp.dir, key, &stop));
    try cache.writeFile(io, .{ .sub_path = "manifest", .data = std.mem.asBytes(&m)[0..5] });
    try t.expectError(error.InvalidCache, readInstalled(io, tmp.dir, key, &stop));
}

test "dense ne only a local installation owner sends the second checkpoint straight to GPU" {
    const t = std.testing;
    defer resetForTest();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var first = Service{ .io = t.io };
    var other = Service{ .io = t.io };
    const contender = try tmp.dir.openDir(t.io, ".", .{});
    defer other.closeInstallation(contender);
    {
        const owner = try tmp.dir.openDir(t.io, ".", .{});
        defer first.closeInstallation(owner);
        try first.lockInstallation(owner);
        first.ready.store(true, .release);
        // Even inspecting the second model's weights would fail this start.
        const second = Service.start(t.io, &[_]void{}, now());
        try t.expect(second == null and !Prompt.canBegin(second) and !engineCache(second));
        try t.expect(Prompt.canBegin(&first) and engineCache(&first) and !disabled());
    }
    try t.expect(!local_owner.load(.acquire));
    // A bare flock, without a resident service, still fails startup.
    try lock(tmp.dir);
    other.lockInstallation(contender) catch |err| {
        other.startup_error = err;
    };
    try t.expect(other.startup_error.? == error.DenseCacheBusy);
    try t.expect(!local_owner.load(.acquire));
    other.startup_deadline = now() + startup_ns;
    other.initialized.set(t.io);
    other.awaitStartup(now());
    try t.expect(disabled());
}

test "dense ne parent lock excludes a second opener and the cap includes the manifest" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const contender = try tmp.dir.openDir(t.io, ".", .{});
    defer contender.close(t.io);
    {
        const owner = try tmp.dir.openDir(t.io, ".", .{});
        defer owner.close(t.io);
        try lock(owner);
        try t.expectError(error.DenseCacheBusy, lock(contender));
    }
    try lock(contender);
    var tree: Tree = .{};
    try tree.account(cap - @sizeOf(Manifest));
    try t.expectError(error.CacheTooLarge, tree.account(1));
    try t.expectError(error.CacheTooLarge, tree.account(std.math.maxInt(u64)));
}

test "dense ne real shape plan accepts engine arithmetic and rejects one CPU multiply" {
    // No checkpoint required. Exercise the serving graph, including both
    // guards, on nonzero deterministic synthetic affine weights.
    const t = std.testing;
    if (builtin.cpu.arch != .aarch64 or c.dn_supported() == 0) return error.SkipZigTest;
    var s = Service{ .io = t.io };
    try t.expect(c.dn_available(s.control()) != 0);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(t.io, &root_buf)];
    try tmp.dir.createDir(t.io, folder, .fromMode(0o700));
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try layerPath(&path_buf, root, 1);
    const word_count = hidden * inner / 8;
    const words = try t.allocator.alloc(u32, word_count + 1);
    defer t.allocator.free(words);
    for (words, 1..) |*word, i| word.* = @as(u32, @intCast(i)) *% 0x9e3779b9;
    const scales = try t.allocator.alloc(u16, hidden * inner / 64);
    defer t.allocator.free(scales);
    @memset(scales, @as(u16, @bitCast(@as(f16, 0x1p-9))));
    const biases = try t.allocator.alloc(u16, scales.len);
    defer t.allocator.free(biases);
    @memset(biases, @as(u16, @bitCast(@as(f16, -0x1p-6))));
    const gate = Packed{ .words = words[0..word_count], .scales = scales, .offsets = biases, .bf = false, .cols = hidden, .group = 64 };
    var up = gate;
    up.words = words[1..]; // keep gate and up distinct even under common-subexpression elimination
    var down = gate;
    down.cols = inner;
    var graph = Graph{};
    _ = try graph.build(s.control(), path, .{ gate, up, down }, 1);
    try t.expect(c.dn_plan(s.control(), path.ptr) == 1);
    try t.expect(c.dn_test_cpu_step(s.control(), path.ptr) == 0);
    try t.expect(!s.stopping());
}

test "dense ne Core ML deadlines use the Zig awake clock in nanoseconds" {
    const t = std.testing;
    const before = std.Io.Timestamp.now(t.io, .awake).toNanoseconds();
    const sample = now();
    const after = std.Io.Timestamp.now(t.io, .awake).toNanoseconds();
    try t.expect(before <= sample and sample <= after);
    // On a freshly booted Mac the clocks can still agree.
    try t.expect(std.mem.indexOf(u8, @embedFile("dense_ne_coreml.m"), "clock_gettime_nsec_np(CLOCK_UPTIME_RAW)") != null);
}

test "dense ne every Core ML wait observes stop and deadline before late completion" {
    const t = std.testing;
    if (c.dn_supported() == 0) return error.SkipZigTest;
    const Probe = struct {
        s: Service,
        polls: usize = 0,
        expired: bool = false,
        cancel: bool,

        fn poll(raw: ?*anyopaque, expired: c_int) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.polls += 1;
            self.expired = expired != 0;
            // Stop after the waiter has entered at least one timed wait,
            // not just before dispatch. Use the real shutdown predicate.
            if (self.cancel and self.polls == 2) self.s.stop.store(true, .release);
            return Service.poll(&self.s, expired);
        }
    };
    const Stage = enum { available, compile, plan, load, buffers, predict, release };
    for ([_]Stage{ .available, .compile, .plan, .load, .buffers, .predict, .release }) |stage| {
        for ([_]bool{ true, false }) |cancel| {
            var probe = Probe{ .s = .{ .io = t.io }, .cancel = cancel };
            const control = c.DN_Control{
                .context = &probe,
                .poll = Probe.poll,
                .lock_fd = -1,
                .test_stall = 1,
                .deadline_ns = now() + 30 * std.time.ns_per_ms,
            };
            const started = now();
            switch (stage) {
                .available => try t.expect(c.dn_available(control) == 0),
                .compile => try t.expect(c.dn_compile(control, "test.mlpackage", "test.mlmodelc") == 0),
                .plan => try t.expect(c.dn_plan(control, "test.mlmodelc") == -1),
                .load => try t.expect(c.dn_load(control, "test.mlmodelc") == null),
                .buffers => try t.expect(c.dn_buffers(control) == null),
                .predict => try t.expect(c.dn_predict(control, null, null) == null),
                .release => c.dn_release(control, null),
            }
            try t.expect(now() - started < 200 * std.time.ns_per_ms);
            try t.expect(probe.polls >= 2);
            try t.expectEqual(cancel, probe.s.stop.load(.acquire));
            try t.expectEqual(!cancel, probe.expired);
        }
    }
}
