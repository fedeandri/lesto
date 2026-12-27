#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include "coreml_pack.h"
#include <errno.h>
#include <stdio.h>
#include <time.h>

static int fail(CP_Result *r, int code, const char *why, NSError *error) {
    snprintf(r->message, sizeof r->message, "%s%s%s", why, error ? ": " : "",
             error.localizedDescription.UTF8String ?: "");
    for (char *p = r->message; *p; ++p) if ((unsigned char)*p < 32) *p = ' ';
    return code;
}

static double now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC) * 1e-9; }

// Model.proto, FeatureTypes.proto and MIL.proto. Only wire types 0 and 2.
// The buffers here contain metadata and inline values, never blob contents.
typedef NSMutableData *PB;
static void varint(PB m, uint64_t n) {
    uint8_t bytes[10];
    size_t i = 0;
    while (n >= 128) { bytes[i++] = 128 | (n & 127); n >>= 7; }
    bytes[i++] = n;
    [m appendBytes:bytes length:i];
}
static void number(PB m, unsigned tag, uint64_t n) {
    varint(m, tag << 3);
    varint(m, n);
}
static void field(PB m, unsigned tag, NSData *bytes) {
    varint(m, tag << 3 | 2);
    varint(m, bytes.length);
    [m appendData:bytes];
}
static PB wrap(unsigned tag, NSData *bytes) {
    PB m = [NSMutableData data];
    field(m, tag, bytes);
    return m;
}
static NSData *utf(NSString *s) { return [s dataUsingEncoding:NSUTF8StringEncoding]; }
static void entry(PB m, unsigned tag, NSString *key, NSData *value) {
    PB pair = wrap(1, utf(key));
    field(pair, 2, value);
    field(m, tag, pair);
}

static PB feature(const CP_Tensor *t) {
    PB shape = [NSMutableData data];
    for (unsigned i = 0; i < t->rank; i++) varint(shape, t->dims[i]);
    PB array = wrap(1, shape);
    number(array, 2, 65552); // ArrayFeatureType.FLOAT16
    PB f = wrap(1, utf(@(t->name)));
    field(f, 3, wrap(5, array));
    return f;
}

enum { MIL_BOOL = 1, MIL_STRING = 2 };
static PB valueType(CP_Tensor t) {
    PB tensor = [NSMutableData data];
    number(tensor, 1, t.type);
    if (t.rank) number(tensor, 2, t.rank);
    for (unsigned i = 0; i < t.rank; i++) {
        PB size = [NSMutableData data];
        number(size, 1, t.dims[i]);
        field(tensor, 3, wrap(1, size));
    }
    return wrap(1, tensor);
}
static PB named(CP_Tensor t) {
    PB n = wrap(1, utf(@(t.name)));
    field(n, 2, valueType(t));
    return n;
}
static PB immediate(CP_Tensor t, NSData *payload) {
    // TensorValue.{ints, bools, strings, bytes}.values
    unsigned tag = t.type == CP_INT32 ? 2 : t.type == MIL_BOOL ? 3 :
                   t.type == MIL_STRING ? 4 : 7;
    PB v = wrap(2, valueType(t));
    field(v, 3, wrap(1, wrap(tag, wrap(1, payload))));
    return v;
}
static PB blob(CP_Tensor t, uint64_t offset) {
    PB file = wrap(1, utf(@"@model_path/weights/weight.bin"));
    number(file, 2, offset); // points at the record, not its payload
    PB v = wrap(2, valueType(t));
    field(v, 5, file);
    return v;
}
static void finishOp(PB block, PB op, CP_Tensor out, PB val) {
    field(op, 3, named(out));
    entry(op, 5, @"name", immediate((CP_Tensor){.type=MIL_STRING}, utf(@(out.name))));
    if (val) entry(op, 5, @"val", val);
    field(block, 3, op);
}
static void bindNames(PB op, NSString *port, NSArray<NSString *> *names) {
    PB argument = [NSMutableData data];
    for (NSString *s in names) field(argument, 1, wrap(1, utf(s)));
    entry(op, 2, port, argument);
}
static void option(PB block, PB op, NSString *owner, NSString *port,
                   uint32_t type, uint32_t length, NSData *payload) {
    NSString *name = [NSString stringWithFormat:@"cp_%@_%@", owner, port];
    CP_Tensor t = {name.UTF8String, type, length != 0, {length}};
    finishOp(block, wrap(1, utf(@"const")), t, immediate(t, payload));
    bindNames(op, port, @[name]);
}

static BOOL valid(const CP_Tensor *t, BOOL constant) {
    const char *s = t->name;
    if (!s || !*s || !strncmp(s, "cp_", 3) || (*s >= '0' && *s <= '9')) return NO;
    if (s[strspn(s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")]) return NO;
    if (t->type != CP_FP16 && !(constant && t->type == CP_INT32)) return NO;
    if (t->rank > 5 || (!constant && !t->rank)) return NO;
    uint64_t bytes = t->type == CP_FP16 ? 2 : 4;
    for (unsigned i = 0; i < t->rank; i++) {
        uint32_t d = t->dims[i];
        if (!d || d > INT32_MAX || bytes > INT64_MAX / d) return NO;
        bytes *= d;
    }
    if (!constant) return YES;
    const CP_Constant *c = (const CP_Constant *)t; // tensor is first
    return c->bytes == bytes && (!!c->data != !!c->fill) &&
           (c->blob == 1 ? t->type == CP_FP16 : !c->blob && c->data && bytes <= INT32_MAX);
}
static int32_t integer(const CP_Constant *c, size_t i) {
    int32_t v;
    memcpy(&v, (const char *)c->data + 4*i, 4);
    return v;
}
static PB inlineValue(const CP_Constant *c) {
    if (c->tensor.type == CP_FP16)
        return immediate(c->tensor, [NSData dataWithBytes:c->data length:c->bytes]);
    PB packed = [NSMutableData data];
    for (size_t i = 0; i < c->bytes / 4; i++) varint(packed, (int64_t)integer(c, i));
    return immediate(c->tensor, packed);
}

static BOOL sameShape(CP_Tensor a, CP_Tensor b) {
    return a.rank == b.rank && !memcmp(a.dims, b.dims, a.rank * sizeof(uint32_t));
}
static uint64_t elements(CP_Tensor a) {
    uint64_t n = 1;
    for (unsigned i = 0; i < a.rank; i++) n *= a.dims[i];
    return n;
}
static int axisIndex(int32_t axis, int rank) {
    return axis >= -rank && axis < rank ? (axis < 0 ? axis + rank : axis) : -1;
}

// Check signatures and shapes while translating. Nothing touches disk or
// invokes a producer until this entire pass (including outputs) succeeds.
typedef NSDictionary<NSString *, NSValue *> *Symbols;
static BOOL operation(PB block, const CP_Op *spec, NSArray<NSString *> *args,
                      Symbols symbols, Symbols constants) {
    NSString *kind = @(spec->kind), *owner = @(spec->output.name);
    PB op = wrap(1, utf(kind));
    CP_Tensor out = spec->output;
    BOOL concat = [kind isEqual:@"concat"], reduce = [kind hasPrefix:@"reduce_"];
    BOOL reshape = [kind isEqual:@"reshape"];
    BOOL unary = [@[@"abs", @"relu"] containsObject:kind];
    BOOL clip = [kind isEqual:@"clip"];
    if (concat ? args.count < 3 : args.count != (unary ? 1 : clip ? 3 : 2)) return NO;
    for (size_t i = 0; i < args.count; i++) {
        const CP_Tensor *t = symbols[args[i]].pointerValue;
        BOOL param = (concat && !i) || ((reshape || reduce) && i == 1);
        if (t->type != (param ? CP_INT32 : CP_FP16)) return NO;
    }
    CP_Tensor x = *(const CP_Tensor *)symbols[args[concat ? 1 : 0]].pointerValue;
    if (!concat) bindNames(op, @"x", @[args[0]]);
    if (unary || clip) {
        if (!sameShape(out, x)) return NO;
        for (size_t i = 1; i < args.count; i++) {
            const CP_Constant *c = constants[args[i]].pointerValue;
            if (!c || c->tensor.rank || c->blob) return NO;
            bindNames(op, i == 1 ? @"alpha" : @"beta", @[args[i]]);
        }
    } else if ([kind isEqual:@"conv"]) {
        const CP_Constant *w = constants[args[1]].pointerValue;
        if (!w || w->tensor.rank != 4 || x.rank != 4 || w->tensor.dims[1] != x.dims[1]) return NO;
        x.dims[1] = w->tensor.dims[0];
        for (int i = 2; i < 4; i++) {
            if (x.dims[i] < w->tensor.dims[i]) return NO;
            x.dims[i] -= w->tensor.dims[i] - 1;
        }
        if (!sameShape(out, x)) return NO;
        bindNames(op, @"weight", @[args[1]]);
        NSData *ones = [NSData dataWithBytes:"\1\1" length:2];
        option(block, op, owner, @"strides", CP_INT32, 2, ones);
        option(block, op, owner, @"pad_type", MIL_STRING, 0, utf(@"valid"));
        option(block, op, owner, @"pad", CP_INT32, 4, [NSMutableData dataWithLength:4]);
        option(block, op, owner, @"dilations", CP_INT32, 2, ones);
        option(block, op, owner, @"groups", CP_INT32, 0, [NSData dataWithBytes:"\1" length:1]);
    } else if (reduce || reshape) {
        const CP_Constant *c = constants[args[1]].pointerValue;
        if (!c || c->tensor.rank != 1) return NO;
        size_t n = c->tensor.dims[0];
        if (reshape) {
            if (n != out.rank || elements(x) != elements(out)) return NO;
            for (size_t i = 0; i < n; i++) if (integer(c,i) != (int32_t)out.dims[i]) return NO;
            bindNames(op, @"shape", @[args[1]]);
        } else {
            unsigned mask = 0;
            for (size_t i = 0; i < n; i++) {
                int a = axisIndex(integer(c,i), x.rank);
                if (a < 0 || (mask & (1u << a))) return NO;
                mask |= 1u << a;
                x.dims[a] = 1;
            }
            uint8_t keep = out.rank == x.rank;
            if (!keep) {
                if (![kind isEqual:@"reduce_sum"]) return NO;
                unsigned rank = 0;
                for (unsigned i = 0; i < x.rank; ++i)
                    if (!(mask & (1u << i))) x.dims[rank++] = x.dims[i];
                x.rank = rank;
            }
            if (!sameShape(out, x)) return NO;
            bindNames(op, @"axes", @[args[1]]);
            option(block, op, owner, @"keep_dims", MIL_BOOL, 0, [NSData dataWithBytes:&keep length:1]);
        }
    } else if (concat) {
        const CP_Constant *c = constants[args[0]].pointerValue;
        if (!c || c->tensor.rank) return NO;
        int a = axisIndex(integer(c,0), x.rank);
        if (a < 0) return NO;
        for (size_t i = 2; i < args.count; i++) {
            CP_Tensor y = *(const CP_Tensor *)symbols[args[i]].pointerValue;
            if (y.rank != x.rank) return NO;
            uint32_t d = y.dims[a];
            y.dims[a] = x.dims[a];
            if (!sameShape(x, y) || INT32_MAX - x.dims[a] < d) return NO;
            x.dims[a] += d;
        }
        if (!sameShape(out, x)) return NO;
        bindNames(op, @"axis", @[args[0]]);
        bindNames(op, @"values", [args subarrayWithRange:NSMakeRange(1, args.count-1)]);
        option(block, op, owner, @"interleave", MIL_BOOL, 0, [NSMutableData dataWithLength:1]);
    } else {
        CP_Tensor y = *(const CP_Tensor *)symbols[args[1]].pointerValue;
        if (out.rank != MAX(x.rank, y.rank)) return NO;
        for (unsigned i = 1; i <= out.rank; i++) {
            unsigned a = i <= x.rank ? x.dims[x.rank-i] : 1;
            unsigned b = i <= y.rank ? y.dims[y.rank-i] : 1;
            if ((a != b && a != 1 && b != 1) || out.dims[out.rank-i] != MAX(a,b)) return NO;
        }
        bindNames(op, @"y", @[args[1]]);
    }
    finishOp(block, op, out, nil);
    return YES;
}

static uint64_t align64(uint64_t n) { return (n + 63) & ~(uint64_t)63; }

static int encode(const CP_Graph *g, PB model, CP_Result *r) {
    if (!g || !g->input_count || !g->inputs || !g->op_count || !g->ops ||
        !g->output_count || !g->outputs || (g->constant_count && !g->constants) ||
        g->constant_count > UINT32_MAX) return fail(r, CP_INVALID, "incomplete graph", nil);
    NSArray *kinds = @[@"conv", @"abs", @"relu", @"clip", @"mul", @"add", @"sub",
                       @"reduce_max", @"reduce_sum", @"maximum", @"real_div", @"reshape", @"concat"];
    NSMutableDictionary *symbols = [NSMutableDictionary dictionary];
    NSMutableDictionary *constants = [NSMutableDictionary dictionary];
    NSMutableDictionary *offsets = [NSMutableDictionary dictionary];
    NSMutableSet *emitted = [NSMutableSet set];
    PB desc = [NSMutableData data], fn = [NSMutableData data], block = [NSMutableData data];
    for (size_t i = 0; i < g->input_count; i++) {
        const CP_Tensor *t = &g->inputs[i];
        if (!valid(t, NO) || symbols[@(t->name)]) return fail(r, CP_INVALID, "invalid input", nil);
        symbols[@(t->name)] = [NSValue valueWithPointer:t];
        field(desc, 1, feature(t));
        field(fn, 1, named(*t));
    }
    uint64_t end = 64;
    for (size_t i = 0; i < g->constant_count; i++) {
        const CP_Constant *c = &g->constants[i];
        if (!valid(&c->tensor, YES) || symbols[@(c->tensor.name)])
            return fail(r, CP_INVALID, "invalid constant or byte count", nil);
        NSString *name = @(c->tensor.name);
        symbols[name] = constants[name] = [NSValue valueWithPointer:c];
        if (c->blob) {
            uint64_t record = align64(end);
            if (record > INT64_MAX - 64 || c->bytes > INT64_MAX - 64 - record)
                return fail(r, CP_INVALID, "weight overflow", nil);
            offsets[name] = @(record);
            end = record + 64 + c->bytes;
        }
    }
    r->weight_bytes = end;
    for (size_t i = 0; i < g->output_count; i++) {
        NSString *name = g->outputs[i] ? @(g->outputs[i]) : nil;
        if (!name.length) return fail(r, CP_INVALID, "invalid output name", nil);
        field(block, 2, utf(name));
    }
    for (size_t i = 0; i < g->op_count; i++) {
        const CP_Op *op = &g->ops[i];
        if (!op->kind || ![kinds containsObject:@(op->kind)])
            return fail(r, CP_INVALID, "unknown operation kind", nil);
        if (!valid(&op->output, NO) || symbols[@(op->output.name)] || !op->inputs)
            return fail(r, CP_INVALID, "invalid operation output or inputs", nil);
        NSMutableArray *args = [NSMutableArray array];
        for (size_t j = 0; j < op->input_count; j++) {
            NSString *name = op->inputs[j] ? @(op->inputs[j]) : nil;
            if (!name || !symbols[name]) return fail(r, CP_INVALID, "unknown or forward reference", nil);
            [args addObject:name];
            const CP_Constant *c = [constants[name] pointerValue];
            if (c && ![emitted containsObject:name]) {
                PB val = c->blob ? blob(c->tensor, [offsets[name] unsignedLongLongValue]) : inlineValue(c);
                finishOp(block, wrap(1, utf(@"const")), c->tensor, val);
                [emitted addObject:name];
            }
        }
        if (!operation(block, op, args, symbols, constants))
            return fail(r, CP_INVALID, "wrong operands or shape", nil);
        symbols[@(op->output.name)] = [NSValue valueWithPointer:&op->output];
    }
    if (emitted.count != g->constant_count) return fail(r, CP_INVALID, "unused constant", nil);
    NSMutableSet *outputs = [NSMutableSet set];
    for (size_t i = 0; i < g->output_count; i++) {
        NSString *name = @(g->outputs[i]);
        const CP_Tensor *t = [symbols[name] pointerValue];
        if (!t || constants[name] || [outputs containsObject:name])
            return fail(r, CP_INVALID, "missing or duplicate output", nil);
        [outputs addObject:name];
        field(desc, 10, feature(t));
    }
    // CoreML8 is the *protobuf* opset for iOS 18 / macOS 15.
    field(fn, 2, utf(@"CoreML8"));
    entry(fn, 3, @"CoreML8", block);
    PB program = [NSMutableData data];
    number(program, 1, 1);
    entry(program, 2, @"main", fn);
    number(model, 1, 9);
    field(model, 2, desc);
    field(model, 502, program);
    return CP_OK;
}

static int weights(const CP_Graph *g, NSURL *url, CP_Result *r) {
    // All supported macOS architectures are little endian.
    uint32_t header[16] = {0, 2};
    for (size_t i = 0; i < g->constant_count; i++) header[0] += g->constants[i].blob;
    FILE *f = fopen(url.fileSystemRepresentation, "wbx");
    if (!f) return fail(r, CP_IO, strerror(errno), nil);
    int rc = CP_OK;
    @try {
        if (fwrite(header, 64, 1, f) != 1) rc = fail(r, CP_IO, "weight header write failed", nil);
        uint64_t end = 64;
        uint8_t chunk[65536], zeros[64] = {0};
        for (size_t i = 0; !rc && i < g->constant_count; i++) {
            const CP_Constant *c = &g->constants[i];
            if (!c->blob) continue;
            uint64_t off = align64(end);
            struct { uint32_t magic, type; uint64_t bytes, data, reserved[5]; }
                record = {0xDEADBEEF, 1, c->bytes, off + 64, {0}};
            if (fwrite(zeros, 1, off-end, f) != off-end || fwrite(&record, 64, 1, f) != 1) {
                rc = fail(r, CP_IO, "weight record write failed", nil);
                break;
            }
            for (uint64_t pos = 0; pos < c->bytes;) {
                size_t n = MIN(sizeof chunk, c->bytes - pos);
                if (c->fill && c->fill(c->context, pos, chunk, n) != n) {
                    rc = fail(r, CP_IO, "short weight callback", nil);
                    break;
                }
                if (fwrite(c->data ? (const uint8_t *)c->data + pos : chunk, 1, n, f) != n) {
                    rc = fail(r, CP_IO, "weight write failed", nil);
                    break;
                }
                pos += n;
            }
            end = record.data + record.bytes;
        }
    } @finally {
        if (fclose(f) && !rc) rc = fail(r, CP_IO, "weight close failed", nil);
    }
    return rc;
}

static int writePackage(const CP_Graph *g, NSURL *pkg, PB model, CP_Result *r) {
    NSString *root = NSUUID.UUID.UUIDString;
    NSDictionary *items = @{
        root: @{@"author":@"com.apple.CoreML", @"description":@"CoreML Model Specification",
                @"name":@"model.mlmodel", @"path":@"com.apple.CoreML/model.mlmodel"},
        NSUUID.UUID.UUIDString: @{@"author":@"com.apple.CoreML", @"description":@"CoreML Model Weights",
                                   @"name":@"weights", @"path":@"com.apple.CoreML/weights"}};
    NSError *error = nil;
    NSData *manifest = [NSJSONSerialization dataWithJSONObject:
        @{@"fileFormatVersion":@"1.0.0", @"itemInfoEntries":items, @"rootModelIdentifier":root}
        options:0 error:&error];
    NSURL *base = [pkg URLByAppendingPathComponent:@"Data/com.apple.CoreML"];
    NSURL *dir = [base URLByAppendingPathComponent:@"weights"];
    if (!manifest || ![NSFileManager.defaultManager createDirectoryAtURL:dir
        withIntermediateDirectories:YES attributes:nil error:&error] ||
        ![manifest writeToURL:[pkg URLByAppendingPathComponent:@"Manifest.json"] options:0 error:&error] ||
        ![model writeToURL:[base URLByAppendingPathComponent:@"model.mlmodel"] options:0 error:&error])
        return fail(r, CP_IO, "writing package", error);
    r->package_bytes = manifest.length + model.length + r->weight_bytes;
    return weights(g, [dir URLByAppendingPathComponent:@"weight.bin"], r);
}

static int build(const CP_Graph *g, const char *path, CP_Result *r) {
    double start = now();
    PB model = [NSMutableData data];
    int rc = encode(g, model, r);
    if (rc) return rc;
    NSString *dest = path ? @(path) : nil;
    BOOL compile = [dest.pathExtension isEqual:@"mlmodelc"];
    if (!compile && ![dest.pathExtension isEqual:@"mlpackage"])
        return fail(r, CP_INVALID, "expected .mlmodelc or .mlpackage path", nil);
    NSURL *out = [NSURL fileURLWithPath:dest isDirectory:YES];
    NSFileManager *fm = NSFileManager.defaultManager;
    if ([fm fileExistsAtPath:out.path]) return fail(r, CP_IO, "destination exists", nil);

    NSURL *parent = out.URLByDeletingLastPathComponent;
    NSString *idString = NSUUID.UUID.UUIDString;
    NSURL *pkg = [parent URLByAppendingPathComponent:[idString stringByAppendingString:@".mlpackage"]];
    NSURL *stage = nil;
    __block NSURL *tmp = nil;
    __block NSError *error = nil;
    if (![fm createDirectoryAtURL:pkg withIntermediateDirectories:NO attributes:nil error:&error])
        return fail(r, CP_IO, "creating package", error);
    @try {
        rc = writePackage(g, pkg, model, r);
        if (rc) return rc;
        r->write_s = now() - start;
        if (compile) {
            start = now();
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            [MLModel compileModelAtURL:pkg completionHandler:^(NSURL *url, NSError *err) {
                tmp = url;
                error = err;
                dispatch_semaphore_signal(done);
            }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (!tmp || error) return fail(r, CP_COMPILE, "Core ML compilation", error);
            if (![fm removeItemAtURL:pkg error:&error]) return fail(r, CP_IO, "removing package", error);
            pkg = nil;
            // Core ML can choose a different volume. Never copy into the
            // public path. Complete all fallible cleanup before publishing.
            stage = [parent URLByAppendingPathComponent:[idString stringByAppendingString:@".mlmodelc"]];
            if (![fm moveItemAtURL:tmp toURL:stage error:&error])
                return fail(r, CP_IO, "staging compiled model", error);
            tmp = nil;
        }
        if (renamex_np((stage ?: pkg).path.fileSystemRepresentation,
                       out.path.fileSystemRepresentation, RENAME_EXCL))
            return fail(r, CP_IO, strerror(errno), nil);
        stage = pkg = nil;
        if (compile) r->compile_s = now() - start;
        return CP_OK;
    } @finally {
        if (tmp) [fm removeItemAtURL:tmp error:NULL];
        if (pkg) [fm removeItemAtURL:pkg error:NULL];
        if (stage) [fm removeItemAtURL:stage error:NULL];
    }
}

int cp_build(const CP_Graph *g, const char *destination, CP_Result *result) {
    CP_Result local;
    CP_Result *r = result ?: &local;
    memset(r, 0, sizeof *r);
    @try {
        @autoreleasepool { return build(g, destination, r); }
    } @catch (...) {
        snprintf(r->message, sizeof r->message, "exception building Core ML package");
        return CP_EXCEPTION;
    }
}
