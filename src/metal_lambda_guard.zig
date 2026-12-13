//! macOS 14 rejects lambdas in Metal source compiled at run time. Only the
//! NAX routes require a new enough compiler (G17 GPU and macOS 26.2+).
const std = @import("std");
const mem = std.mem;
const io = std.testing.io;
const allocator = std.testing.allocator;
const whitespace = &std.ascii.whitespace;

const nax_only = [_][]const u8{
    "src/qmv_nax2.zig", // transformer.naxAvailable() gates the two-bit tensor route.
    "src/lane_qmm.zig", // transformer.naxAvailable() gates lane matmul and weight tiling.
    "src/kernels/nax_attention.metal", // transformer.verifyQmmNaxAvailable() gates prefill attention.
    "src/kernels/nax_tiles.metal", // transformer.verifyQmmNaxAvailable() gates the attention tile header.
    "src/kernels/gather_qmm_nax_header.metal", // transformer.verifyQmmNaxAvailable() gates sorted gather.
    "src/kernels/gather_qmm_nax_mapped_header.metal", // transformer.verifyQmmNaxAvailable() gates mapped and paired gather.
    "lib/mlx-src/mlx/backend/metal/kernels/steel/gemm/nax.h", // transformer.naxAvailable() gates lane_qmm's tiled prefill.
};

fn nameChar(c: u8) bool {
    return c == '_' or std.ascii.isAlphanumeric(c);
}

fn captureList(text: []const u8) bool {
    const list = mem.trim(u8, text, whitespace);
    if (list.len == 0) return true;
    var items = mem.splitScalar(u8, list, ',');
    while (items.next()) |item| {
        var name = mem.trim(u8, item, whitespace);
        if (mem.eql(u8, name, "&") or mem.eql(u8, name, "=")) continue;
        if (mem.cutPrefix(u8, name, "&")) |rest| name = mem.trimStart(u8, rest, whitespace);
        // "this" follows the same spelling rules as an identifier.
        if (name.len == 0 or std.ascii.isDigit(name[0])) return false;
        for (name) |c| if (!nameChar(c)) return false;
    }
    return true;
}

fn hasLambda(line: []const u8) bool {
    for (line, 0..) |c, i| {
        if (c != '[') continue;
        if (i != 0) {
            const prev = line[i - 1];
            if (nameChar(prev) or prev == ']' or prev == ')') continue;
        }
        const captures, const rest = mem.cutScalar(u8, line[i + 1 ..], ']') orelse return false;
        const tail = mem.trimStart(u8, rest, whitespace);
        if (tail.len == 0 or (tail[0] != '(' and tail[0] != '{')) continue;
        if (captureList(captures)) return true;
    }
    return false;
}

const Guard = struct {
    seen: [nax_only.len]bool = @splat(false),
    failed: bool = false,

    fn scanFile(self: *Guard, root: []const u8, relative: []const u8) !void {
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, relative });
        defer allocator.free(path);
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited) catch |err| {
            std.debug.print("{s}: cannot read Metal sources: {s}\n", .{ path, @errorName(err) });
            self.failed = true;
            return;
        };
        defer allocator.free(text);

        const zig = mem.endsWith(u8, path, ".zig");
        var lines = mem.splitScalar(u8, text, '\n');
        var number: usize = 0;
        while (lines.next()) |line| {
            number += 1;
            var metal = line;
            if (zig) metal = mem.cutPrefix(u8, mem.trimStart(u8, line, whitespace), "\\\\") orelse continue;
            if (!hasLambda(metal)) continue;
            for (nax_only, 0..) |allowed, i| {
                if (mem.eql(u8, path, allowed)) {
                    self.seen[i] = true;
                    break;
                }
            } else {
                std.debug.print("{s}:{d}: Metal lambda unsupported on macOS 14: {s}\n", .{ path, number, metal });
                self.failed = true;
            }
        }
    }

    // Follow the actual @embedFile calls, including ones added later. Tokenize
    // so comments, whitespace and line breaks do not change the header set.
    fn scanSteelHeaders(self: *Guard) !void {
        const source = try std.Io.Dir.cwd().readFileAllocOptions(io, "lib/mlx_steel_sources.zig", allocator, .unlimited, .of(u8), 0);
        defer allocator.free(source);
        var tokens = std.zig.Tokenizer.init(source);
        while (true) {
            const token = tokens.next();
            if (token.tag == .eof) break;
            if (token.tag != .builtin or !mem.eql(u8, source[token.loc.start..token.loc.end], "@embedFile")) continue;
            if (tokens.next().tag != .l_paren) return error.ExpectedLiteralHeaderPath;
            const arg = tokens.next();
            var end = tokens.next();
            if (end.tag == .comma) end = tokens.next();
            if (arg.tag != .string_literal or end.tag != .r_paren) return error.ExpectedLiteralHeaderPath;
            const relative = try std.zig.string_literal.parseAlloc(allocator, source[arg.loc.start..arg.loc.end]);
            defer allocator.free(relative);
            try self.scanFile("lib", relative);
        }
    }
};

test "metal lambda guard: runtime sources may use lambdas only behind a NAX gate" {
    var guard: Guard = .{};
    const src = try std.Io.Dir.cwd().openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    var walker = try src.walk(allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (mem.endsWith(u8, entry.path, ".zig") or mem.endsWith(u8, entry.path, ".metal"))
            try guard.scanFile("src", entry.path);
    }
    try guard.scanSteelHeaders();

    for (nax_only, guard.seen) |path, seen| {
        if (seen) continue;
        std.debug.print("{s}: stale Metal lambda exception (missing file or no lambda)\n", .{path});
        guard.failed = true;
    }
    try std.testing.expect(!guard.failed);
}

test "metal lambda guard: capture lists versus subscripts, arrays and attributes" {
    for ([_][]const u8{
        "[]() {}",
        "auto f = [ ] { return 1; };",
        "auto project = [&](uint p, uint row, uint c) -> float4 {",
        "call([=] (auto x) {",
        "[this] {",
        "[x](){",
        "[&x, y] (int i) {",
        "a[i] = [ =, & _name2,\tthis ]\t{",
        "dispatch([&, x1](){",
    }) |line| try std.testing.expect(hasLambda(line));

    for ([_][]const u8{
        "float xr[16];",
        "float acc[ROWS] {0.0f};",
        "x[i] + y[j];",
        "f[x](y)",
        "f2[&] {",
        "f_[x]()",
        "table[i][j](x)",
        "get()[i] (x)",
        "[[kernel]]",
        "uint3 pos [[thread_position_in_grid]]) {",
        "[[kernel]] (",
        "[16]()",
        "[i + 1] {",
        "[x y]()",
        "[,x]()",
        "[x,]()",
        "[&] ;",
        "[=]",
        "[this",
    }) |line| try std.testing.expect(!hasLambda(line));
}
