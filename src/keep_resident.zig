//! Renew MLX's standing residency requests after activity, without submitting GPU work.
const std = @import("std");
const crt = @import("crt.zig");
const log = @import("log.zig");
const mlx = @import("mlx.zig");
const status = @import("status.zig");
const Mutex = @import("os_mutex.zig").Mutex;

const gb = 1 << 30;
const key = "LESTO_KEEP_RESIDENT_S";

fn seconds(raw: []const u8) ?i64 {
    for (raw) |c| if (!std.ascii.isDigit(c)) return null;
    const n = std.fmt.parseUnsigned(u16, raw, 10) catch return null;
    return if (n >= 1 and n <= 3600) n else null;
}

fn decline(total: u64, wired: u64, available: u64) ?enum { total, available } {
    if (total -| wired < 12 * gb) return .total;
    // Available already excludes wired pages.
    return if (available < 4 * gb) .available else null;
}

const Hold = struct { since: i64, next: i64 = 0, asks: usize = 0, bytes: usize = 0 };
const Action = enum { wait, begin, ask, time, activity, pressure, unload };

// Leave a burst of decode steps half a second to finish before measuring headroom.
const quiet_ms = 500;

fn due(h: ?Hold, mark: i64) i64 {
    return if (h) |v| v.next else mark + quiet_ms;
}

fn action(h: ?Hold, now: i64, last: ?i64, limit: i64, pressure: bool) Action {
    const mark = last orelse return if (h == null) .wait else .unload;
    if (h) |v| if (v.since != mark) return .activity;
    if (now - mark >= limit) return .time;
    if (pressure) return .pressure;
    if (now < due(h, mark)) return .wait;
    return if (h == null) .begin else .ask;
}

var window_s = std.atomic.Value(i64).init(0);
var worker_io: std.Io = undefined;
var changed: std.Io.Event = .unset;
const idle = -1;
const paused = std.math.maxInt(i64);
var last_ms = std.atomic.Value(i64).init(idle);
// Only the worker and unload take this lock, never the activity path.
var mutex: Mutex = .{};
var hold: ?Hold = null;

fn enable(io: std.Io, s: i64) void {
    worker_io = io;
    changed.reset();
    last_ms.store(idle, .monotonic);
    window_s.store(s, .release);
}

pub fn start(io: std.Io) ?std.Thread {
    if (@import("builtin").os.tag != .macos) return null;
    const raw = std.c.getenv(key) orelse return null;
    const s = seconds(std.mem.span(raw)) orelse {
        log.warn("[keep-resident] {s} must be a whole number from 1 to 3600; off\n", .{key});
        return null;
    };
    enable(io, s);
    return std.Thread.spawn(.{}, loop, .{s}) catch |err| {
        window_s.store(0, .release);
        log.warn("[keep-resident] thread spawn failed ({s}); off\n", .{@errorName(err)});
        return null;
    };
}

/// Only a new request reaching the model may replace the pressure sentinel.
pub fn request() void {
    if (window_s.load(.acquire) == 0) return;
    last_ms.store(crt.monotonicMs(), .release);
    changed.set(worker_io);
}

pub fn touch() void {
    if (window_s.load(.acquire) == 0) return;
    const now = crt.monotonicMs();
    const prev = last_ms.fetchMax(now, .acq_rel);
    // Inside a burst the first ask can only move later. fetchMax leaves paused alone.
    if (prev == idle or now - prev >= quiet_ms) changed.set(worker_io);
}

fn lastMark() ?i64 {
    return switch (last_ms.load(.acquire)) {
        idle, paused => null,
        else => |mark| mark,
    };
}

// Never erase activity that arrived during a pressure or headroom read.
fn disarm(mark: i64, pressure: bool) bool {
    return last_ms.cmpxchgStrong(mark, if (pressure) paused else idle, .acq_rel, .acquire) == null;
}

fn end(now: i64, reason: Action) void {
    if (hold) |h| log.info("[keep-resident] held {d} ms, asked {d} times, {d} MB, ended: {s}\n", .{ now - h.since, h.asks, h.bytes >> 20, @tagName(reason) });
    hold = null;
}

/// Drain any in-flight ask and exclude the worker through the last free.
pub fn lockForUnload() bool {
    if (window_s.load(.acquire) == 0) return false;
    mutex.lock();
    return true;
}

pub fn unlockAfterUnload(empty: bool) void {
    if (empty) {
        last_ms.store(idle, .release);
        end(crt.monotonicMs(), .unload);
    }
    mutex.unlock();
}

pub fn stop(thread: std.Thread) void {
    mutex.lock();
    window_s.store(0, .release);
    changed.set(worker_io);
    unlockAfterUnload(true);
    thread.join();
}

// An event stays set even if the mark falls between reading last_ms and waiting.
fn waitForChange(ms: ?i64) void {
    mutex.unlock();
    defer mutex.lock();
    if (ms) |timeout| {
        changed.waitTimeout(worker_io, .{ .duration = .{
            .raw = .fromMilliseconds(timeout),
            .clock = .awake,
        } }) catch return;
    } else {
        changed.waitUncancelable(worker_io);
    }
    changed.reset();
}

const Metal = struct {
    const wait = waitForChange;

    fn underPressure() bool {
        return status.underMemoryPressure(status.memoryPressureLevel());
    }

    fn begin(mark: i64) ?Hold {
        const wired = mlx.mlx_lesto_residency(false);
        if (wired == 0) return null; // No sets in use, e.g. on macOS 14.
        if (decline(status.getTotalMemBytes(), wired, status.getAvailableMemBytes())) |reason| {
            log.info("[keep-resident] not held: {s}\n", .{@tagName(reason)});
            return null;
        }
        return .{ .since = mark };
    }

    fn ask() usize {
        return mlx.mlx_lesto_residency(true);
    }
};

fn loop(s: i64) void {
    runWorker(s, Metal);
}

fn runWorker(s: i64, comptime Ops: type) void {
    const limit = s * 1000;
    var announced = false;
    mutex.lock();
    defer mutex.unlock();
    while (window_s.load(.monotonic) != 0) {
        const mark = lastMark() orelse {
            Ops.wait(null);
            continue;
        };
        if (!announced) {
            announced = true;
            log.info("[keep-resident] on: memory stays resident for {d} s after the last activity (LESTO_KEEP_RESIDENT_S)\n", .{s});
        }
        const now = crt.monotonicMs();
        const pressure = now >= due(hold, mark) and Ops.underPressure();
        switch (action(hold, now, mark, limit, pressure)) {
            .wait => Ops.wait(@min(due(hold, mark), mark + limit) - now),
            .begin, .ask => {
                var h = hold orelse Ops.begin(mark) orelse {
                    _ = disarm(mark, false);
                    continue;
                };
                if (lastMark() != mark) continue;
                h.bytes = Ops.ask();
                h.asks += 1;
                h.next = now + 1000;
                hold = h;
            },
            else => |reason| {
                if (reason == .activity or disarm(mark, reason == .pressure)) end(now, reason);
            },
        }
    }
}

test "keep-resident switch: only whole seconds from 1 through 3600" {
    try std.testing.expectEqual(@as(?i64, 1), seconds("1"));
    try std.testing.expectEqual(@as(?i64, 60), seconds("060"));
    try std.testing.expectEqual(@as(?i64, 3600), seconds("3600"));
    for ([_][]const u8{ "", "0", "3601", "99999999999", "1.5", "-1", "+1", " 3", "3 ", "1_0", "1s" }) |raw|
        try std.testing.expect(seconds(raw) == null);
}

test "keep-resident rule: leave 12 GB outside the sets and 4 GB available" {
    for ([_]u64{ 36, 32, 24 }) |ram| {
        try std.testing.expect((decline(ram * gb, 19 * gb, 8 * gb) == null) == (ram != 24));
        try std.testing.expect(decline(ram * gb, 19 * gb, 3 * gb) != null);
    }
    try std.testing.expect(decline(31 * gb, 19 * gb, 4 * gb) == null);
    try std.testing.expect(decline(31 * gb - 1, 19 * gb, 4 * gb).? == .total);
    try std.testing.expect(decline(31 * gb, 19 * gb, 4 * gb - 1).? == .available);
    try std.testing.expect(decline(0, 19 * gb, 8 * gb).? == .total);
}

test "keep-resident hold: quiet after activity, renew, expire, interrupt and unload" {
    const expect = std.testing.expectEqual;
    try expect(Action.wait, action(null, 1000, null, 2000, false));
    try expect(Action.wait, action(null, 1499, 1000, 2000, false));
    try expect(Action.begin, action(null, 1500, 1000, 2000, false));
    try expect(Action.begin, action(null, 1500, 1000, 1000, false));
    try expect(Action.time, action(null, 2000, 1000, 1000, false));
    const h = Hold{ .since = 1000, .next = 2500, .asks = 1 };
    try expect(Action.wait, action(h, 2499, 1000, 2000, false));
    try expect(Action.ask, action(h, 2500, 1000, 2000, false));
    try expect(Action.time, action(h, 3000, 1000, 2000, false));
    try expect(Action.activity, action(h, 1600, 1600, 2000, false));
    try expect(Action.unload, action(h, 1600, null, 2000, false));
    try expect(Action.pressure, action(h, 2500, 1000, 2000, true));
    try expect(Action.wait, action(null, 2600, null, 2000, false));
    try expect(Action.pressure, action(null, 3200, 2700, 2000, true));
    try expect(Action.begin, action(null, 3900, 3400, 2000, false));
}

fn schedulerBody(comptime name: []const u8) ![]const u8 {
    const src = @embedFile("scheduler.zig");
    const from = std.mem.indexOf(u8, src, "\nfn " ++ name ++ "(") orelse return error.MissingFunction;
    const to = std.mem.indexOfPos(u8, src, from, "\n}\n") orelse return error.MissingFunctionEnd;
    return src[from..to];
}

test "keep-resident marks: one per shared tick and at completion, never on a connection" {
    const expect = std.testing.expect;
    const call = "keep_resident.touch();";
    const tick = try schedulerBody("runDecodeTick");
    try expect(std.mem.count(u8, tick, call) == 1);
    try expect(std.mem.indexOf(u8, tick, "if (active.len == 0) return;\n    " ++ call) != null);
    try expect(std.mem.indexOf(u8, tick, call).? < std.mem.indexOf(u8, tick, "if (active.len == 1").?);
    try expect(std.mem.indexOf(u8, try schedulerBody("finishSlot"), call) != null);
    const prefill = try schedulerBody("runPrefill");
    try expect(std.mem.indexOf(u8, prefill, "keep_resident.request();").? < std.mem.indexOf(u8, prefill, "try Generator.initWithOptions(").?);
    try expect(std.mem.indexOf(u8, prefill, "defer " ++ call) != null);
    const server = @embedFile("server.zig");
    try expect(std.mem.indexOf(u8, server, "keep_resident.touch") == null);
    try expect(std.mem.indexOf(u8, server, "keep_resident.request") == null);
    try expect(std.mem.indexOf(u8, @embedFile("keep_warm.zig"), "keep_resident") == null);
    try expect(std.mem.indexOf(u8, @embedFile("generate.zig"), "keep_resident") == null);
}

test "keep-resident long reply: a 45 s drafter reply gets 30 s from completion" {
    const expect = std.testing.expectEqual;
    const limit = 30_000;
    var mark: i64 = 0;
    // One scheduler tick per draft round, not per accepted token.
    for (0..450) |round| {
        mark = @intCast(round * 100);
        try expect(Action.wait, action(null, mark + 99, mark, limit, false));
    }
    // The terminator at 45 s is a separate mark after the last round.
    mark = 45_000;
    try expect(Action.wait, action(null, 45_499, mark, limit, false));
    try expect(Action.begin, action(null, 45_500, mark, limit, false));
    var h = Hold{ .since = mark, .next = 46_500 };
    while (h.next < 75_000) : (h.next += 1000) {
        try expect(Action.ask, action(h, h.next, mark, limit, false));
    }
    try expect(Action.wait, action(h, 74_999, mark, limit, false));
    try expect(Action.time, action(h, 75_000, mark, limit, false));
}

test "keep-resident poller: one connection per second cannot arm, extend or revive a hold" {
    const poll = @import("keep_warm.zig").touch;
    const expect = std.testing.expect;
    enable(std.testing.io, 3);
    defer window_s.store(0, .release);
    poll();
    try expect(lastMark() == null);
    last_ms.store(1000, .release);
    var h = Hold{ .since = 1000, .next = 2000 };
    for (2..5) |sec| {
        const now: i64 = @intCast(sec * 1000);
        poll();
        try expect(lastMark() == h.since);
        const expected: Action = if (sec == 4) .time else .ask;
        try std.testing.expectEqual(expected, action(h, now, lastMark(), 3000, false));
        h.next += 1000;
    }
    request();
    const mark = lastMark().?;
    const reason = action(.{ .since = mark }, mark + 1500, mark, 3000, true);
    try expect(reason == .pressure);
    try expect(disarm(mark, reason == .pressure));
    for (2..8) |sec| {
        poll();
        try expect(action(null, mark + @as(i64, @intCast(sec * 1000)), lastMark(), 3000, false) == .wait);
    }
    touch(); // Not even a late step from the same request can lift pressure.
    try expect(lastMark() == null);
    request();
    try expect(lastMark() != null);
}

test "keep-resident unload: a survivor keeps the deadline, the last free disarms it" {
    enable(std.testing.io, 3);
    defer window_s.store(0, .release);
    last_ms.store(1000, .release);
    try std.testing.expect(lockForUnload());
    hold = .{ .since = 1000, .next = 2500 };
    unlockAfterUnload(false);
    try std.testing.expectEqual(Action.ask, action(hold, 2500, lastMark(), 3000, false));
    try std.testing.expectEqual(Action.time, action(hold, 4000, lastMark(), 3000, false));
    try std.testing.expect(lockForUnload());
    unlockAfterUnload(true);
    try std.testing.expect(hold == null and lastMark() == null);
}

test "keep-resident touch: wake just before sleep and return during an ask" {
    const Probe = struct {
        var sleeping: std.Io.Event = .unset;
        var marked: std.Io.Event = .unset;
        var asking: std.Io.Event = .unset;
        var returned: std.Io.Event = .unset;
        var saw_mark = false;
        var saw_return = false;

        fn reached(event: *std.Io.Event) bool {
            const deadline = crt.monotonicMs() + 1500;
            while (!event.isSet() and crt.monotonicMs() < deadline) crt.sleepMs(1);
            return event.isSet();
        }

        fn wait(ms: ?i64) void {
            if (ms == null) {
                // The worker has read idle but has not entered its real wait.
                sleeping.set(worker_io);
                saw_mark = reached(&marked);
            }
            waitForChange(ms);
        }

        fn underPressure() bool {
            return false;
        }

        fn begin(mark: i64) ?Hold {
            return .{ .since = mark };
        }

        fn ask() usize {
            asking.set(worker_io);
            saw_return = reached(&returned);
            return 1;
        }

        fn run() void {
            runWorker(3, @This());
        }
    };
    enable(std.testing.io, 3);
    defer window_s.store(0, .release);
    {
        const thread = try std.Thread.spawn(.{}, Probe.run, .{});
        defer stop(thread);
        try std.testing.expect(Probe.reached(&Probe.sleeping));
        touch();
        Probe.marked.set(worker_io);
        try std.testing.expect(Probe.reached(&Probe.asking));
        touch();
        Probe.returned.set(worker_io);
    }
    try std.testing.expect(Probe.saw_mark);
    try std.testing.expect(Probe.saw_return);
}

test "keep-resident ask: renew every set while the GPU thread allocates and frees" {
    if (@import("builtin").os.tag != .macos or mlx.noGpuBackend()) return error.SkipZigTest;
    const os = @import("transformer.zig");
    var version: [64]u8 = undefined;
    if (!os.macosVersionAtLeast(os.macosProductVersion(&version) orelse "", 15, 0)) return error.SkipZigTest;

    const stream = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    // Force actual inserts and erases rather than just recycling a cached buffer.
    var cache: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&cache, 0));
    defer _ = mlx.mlx_set_cache_limit(&cache, cache);
    try mlx.check(mlx.mlx_clear_cache());
    var wired: usize = 0;
    try mlx.check(mlx.mlx_set_wired_limit(&wired, 128 << 20));
    defer _ = mlx.mlx_set_wired_limit(&wired, wired);

    const n = 1 << 20;
    const bytes = n * @sizeOf(f32);
    var anchor = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(anchor);
    try mlx.check(mlx.mlx_arange(&anchor, 0, n, 1, .float32, stream));
    try mlx.check(mlx.mlx_array_eval(anchor));
    const commits = mlx.mlx_lesto_command_buffers_committed();
    try std.testing.expect(mlx.mlx_lesto_residency(false) >= bytes);
    try std.testing.expect(mlx.mlx_lesto_residency(true) >= bytes);
    try std.testing.expectEqual(commits, mlx.mlx_lesto_command_buffers_committed());

    const Probe = struct {
        fn run(ok: *bool) void {
            for (0..1000) |_| {
                if (mlx.mlx_lesto_residency(true) < bytes) ok.* = false;
            }
        }
    };
    var ok = true;
    {
        const worker = try std.Thread.spawn(.{}, Probe.run, .{&ok});
        defer worker.join();
        for (0..1000) |_| {
            var scratch = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scratch);
            try mlx.check(mlx.mlx_arange(&scratch, 0, 16384, 1, .float32, stream));
            try mlx.check(mlx.mlx_array_eval(scratch));
        }
    }
    try std.testing.expect(ok);
    try mlx.checkError();
}
