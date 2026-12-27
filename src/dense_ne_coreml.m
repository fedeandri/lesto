#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import "dense_ne_coreml.h"
#include <fcntl.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

// vtool lowers the deployment target *after* compilation. @available would
// constant-fold, and a direct class message would bind the 14.4 class at launch.
int dn_supported(void) {
#ifndef __arm64__
    return 0;
#endif
    @autoreleasepool {
        return [NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:
                    (NSOperatingSystemVersion){15, 0, 0}];
    }
}

// One heap-owned completion, including a duplicate of the install lock for
// operations on model URLs. The completion can run after both workers and the
// service have gone away. Only a successful semaphore wait reads the result.
@interface LestoDenseCall : NSObject {
@public
    dispatch_semaphore_t done;
    id result;
    int lockFD;
}
@end
@implementation LestoDenseCall
- (void)dealloc {
    if (lockFD >= 0) close(lockFD);
}
@end

typedef void (^Completion)(id);
typedef void (^Start)(Completion);
// Timing policy belongs to the prompt/startup gate, not to individual
// suboperations. In particular buffer creation cannot restart a prediction.
uint64_t dn_now_ns(void) {
    // Like dispatch_time(DISPATCH_TIME_NOW, ...) and Zig's .awake,
    // uptime excludes time asleep.
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}
enum { PollMs = 1 };

static id run(DN_Control control, Start start) {
    LestoDenseCall *call = [LestoDenseCall new];
    call->lockFD = -1;
    call->done = dispatch_semaphore_create(0);
    if (control.lock_fd >= 0) {
        call->lockFD = fcntl(control.lock_fd, F_DUPFD_CLOEXEC, 0);
        if (call->lockFD < 0) return nil;
    }
    const uint64_t deadline = control.deadline_ns;
    Completion finish = ^(id value) {
        call->result = value;
        dispatch_semaphore_signal(call->done);
    };
    // Even *starting* an async Core ML operation can block. Never pass
    // control (in particular its borrowed poll context) to the queue.
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
#ifdef LESTO_DENSE_TEST
    if (control.test_stall) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC), queue, ^{ finish(nil); });
    } else
#endif
    dispatch_async(queue, ^{
        @autoreleasepool {
            @try { start(finish); }
            @catch (...) { finish(nil); }
        }
    });
    for (;;) {
        uint64_t now = dn_now_ns();
        int expired = now >= deadline;
        if (control.poll(control.context, expired) || expired) return nil;
        uint64_t slice = MIN(deadline - now, PollMs * NSEC_PER_MSEC);
        if (!dispatch_semaphore_wait(call->done, dispatch_time(DISPATCH_TIME_NOW, slice))) {
            expired = dn_now_ns() >= deadline;
            if (control.poll(control.context, expired) || expired) return nil;
            return call->result;
        }
    }
}

int dn_available(DN_Control control) {
    @autoreleasepool {
        if (!dn_supported()) return 0;
        return run(control, ^(Completion finish) {
            if (!NSClassFromString(@"MLComputePlan")) { finish(nil); return; }
            for (id device in MLAllComputeDevices()) {
                if ([device isKindOfClass:MLNeuralEngineComputeDevice.class]) {
                    finish(@YES);
                    return;
                }
            }
            finish(nil);
        }) != nil;
    }
}

// cp_build only writes an mlpackage. Its synchronous compilation path waits
// forever. Here even a late successful compilation deletes its temporary URL;
// only the waiter may publish, and the manifest is still committed last.
@interface LestoDenseTemp : NSObject
@property(nonatomic, strong) NSURL *url;
@end
@implementation LestoDenseTemp
- (void)dealloc {
    if (_url) [NSFileManager.defaultManager removeItemAtURL:_url error:NULL];
}
@end

int dn_compile(DN_Control control, const char *package, const char *destination) {
    @autoreleasepool {
        @try {
            NSURL *source = [NSURL fileURLWithPath:@(package) isDirectory:YES];
            LestoDenseTemp *tmp = run(control, ^(Completion finish) {
                [MLModel compileModelAtURL:source completionHandler:^(NSURL *url, NSError *error) {
                    LestoDenseTemp *item = [LestoDenseTemp new];
                    item.url = url;
                    finish(error || !url ? nil : item);
                }];
            });
            if (!tmp) return 0;
            NSFileManager *fm = NSFileManager.defaultManager;
            NSURL *stage = [source.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"pending.mlmodelc"];
            if (![fm removeItemAtURL:source error:NULL] ||
                ![fm moveItemAtURL:tmp.url toURL:stage error:NULL]) return 0;
            tmp.url = nil;
            return renamex_np(stage.fileSystemRepresentation, destination, RENAME_EXCL) == 0;
        } @catch (...) { return 0; }
    }
}

static MLModelConfiguration *configuration(void) {
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    return config;
}

// Dispatch via a typed class object, not a reference to _OBJC_CLASS_$_MLComputePlan.
@protocol LestoPlanLoader
+ (void)loadContentsOfURL:(NSURL *)url configuration:(MLModelConfiguration *)config
        completionHandler:(void (^)(MLComputePlan *, NSError *))handler API_AVAILABLE(macos(14.4));
@end

// CPUAndNeuralEngine alone doesn't guarantee placement. Check the guard as
// well as the dense path; a const or a view doesn't perform arithmetic.
static BOOL accepted(MLComputePlan *plan, BOOL injectCPU) API_AVAILABLE(macos(14.4)) {
    (void)injectCPU; // fault injection is compiled out of the server
    MLModelStructureProgram *program = plan.modelStructure.program;
    unsigned conv = 0;
    for (MLModelStructureProgramOperation *op in program.functions[@"main"].block.operations) {
        // Core ML includes the opset, e.g. ios18.conv.
        NSString *kind = [op.operatorName componentsSeparatedByString:@"."].lastObject;
        if ([kind isEqual:@"const"]) continue;
        MLComputePlanDeviceUsage *usage = [plan computeDeviceUsageForMLProgramOperation:op];
        if (!usage && [kind isEqual:@"reshape"]) continue;
        id device = usage.preferredComputeDevice;
#ifdef LESTO_DENSE_TEST
        if (injectCPU && [kind isEqual:@"mul"]) {
            for (id d in MLAllComputeDevices())
                if ([d isKindOfClass:MLCPUComputeDevice.class]) device = d;
            injectCPU = NO;
        }
#endif
        if (![device isKindOfClass:MLNeuralEngineComputeDevice.class]) return NO;
        if ([kind isEqual:@"conv"]) ++conv;
    }
    return conv == 3 + 4 * 3;
}

static int checkPlan(DN_Control control, const char *path, BOOL injectCPU) {
    @autoreleasepool {
        if (!dn_supported()) return 0;
        if (@available(macOS 14.4, *)) {
            Class<LestoPlanLoader> loader = NSClassFromString(@"MLComputePlan");
            if (!loader) return -1;
            NSURL *url = [NSURL fileURLWithPath:@(path) isDirectory:YES];
            NSNumber *result = run(control, ^(Completion finish) {
                [loader loadContentsOfURL:url configuration:configuration()
                        completionHandler:^(MLComputePlan *plan, NSError *err) {
                    @autoreleasepool {
                        @try {
                            if (err || !plan) { finish(nil); return; }
#ifdef LESTO_DENSE_TEST
                            // A failed plan request is NOT a successful rejection test.
                            if (injectCPU && !accepted(plan, NO)) { finish(nil); return; }
#endif
                            finish(@(accepted(plan, injectCPU)));
                        } @catch (...) { finish(nil); }
                    }
                }];
            });
            return result ? result.intValue : -1;
        }
        return -1;
    }
}

int dn_plan(DN_Control control, const char *path) {
    return checkPlan(control, path, NO);
}

#ifdef LESTO_DENSE_TEST
int dn_test_cpu_step(DN_Control control, const char *path) {
    return checkPlan(control, path, YES);
}
#endif

void *dn_load(DN_Control control, const char *path) {
    @autoreleasepool {
        if (!dn_supported()) return NULL;
        NSURL *url = [NSURL fileURLWithPath:@(path) isDirectory:YES];
        id result = run(control, ^(Completion finish) {
            NSError *err = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:configuration() error:&err];
            finish(err ? nil : model);
        });
        return (__bridge_retained void *)result;
    }
}

void dn_release(DN_Control control, void *object) {
    @autoreleasepool {
        // Transfer the +1 to the queue, not to an automatic on the waiter.
        control.lock_fd = -1;
        run(control, ^(Completion finish) {
            (void)CFBridgingRelease(object);
            finish(nil);
        });
    }
}

enum { Width = 2048, Hidden = 2816, Stats = 8 };

@interface LestoDenseBuffers : NSObject {
@public
    CVPixelBufferPoolRef pool;
    MLMultiArray *x, *y, *stats;
    MLDictionaryFeatureProvider *features;
}
@end

@implementation LestoDenseBuffers
- (void)dealloc {
    if (pool) CVPixelBufferPoolRelease(pool);
}
@end

static NSDictionary *attributes(int channels) {
    return @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_OneComponent16Half),
             (id)kCVPixelBufferWidthKey: @(Width), (id)kCVPixelBufferHeightKey: @(channels),
             (id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
}

static MLMultiArray *makeArray(CVPixelBufferPoolRef pool, int channels) {
    CVPixelBufferRef pb = NULL;
    CVReturn rc = pool ? CVPixelBufferPoolCreatePixelBuffer(NULL, pool, &pb) :
        CVPixelBufferCreate(NULL, Width, channels, kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)attributes(channels), &pb);
    if (rc || !pb) return nil;
    @try {
        if (CVPixelBufferGetBytesPerRow(pb) != Width * sizeof(uint16_t)) return nil;
        return [[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(channels), @1, @(Width)]];
    } @finally {
        CVPixelBufferRelease(pb);
    }
}

static LestoDenseBuffers *makeBuffers(void) {
    @autoreleasepool {
        @try {
            LestoDenseBuffers *b = [LestoDenseBuffers new];
            if (CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attributes(Hidden), &b->pool))
                return NULL;
            b->x = makeArray(b->pool, Hidden);
            b->stats = makeArray(NULL, Stats);
            if (!b->x || !b->stats) return NULL;
            b->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:
                @{@"x":[MLFeatureValue featureValueWithMultiArray:b->x]} error:NULL];
            if (b->features) return b;
        } @catch (...) {}
        return NULL;
    }
}

void *dn_buffers(DN_Control control) {
    @autoreleasepool {
        id b = run(control, ^(Completion finish) { finish(makeBuffers()); });
        return (__bridge_retained void *)b;
    }
}

static void *lockBase(CVPixelBufferRef pb, CVOptionFlags flags) {
    if (!pb || CVPixelBufferLockBaseAddress(pb, flags)) return NULL;
    void *ptr = CVPixelBufferGetBaseAddress(pb);
    if (!ptr) CVPixelBufferUnlockBaseAddress(pb, flags);
    return ptr;
}

uint16_t *dn_input(void *buffers) {
    @try {
        LestoDenseBuffers *b = (__bridge LestoDenseBuffers *)buffers;
        return lockBase(b->x.pixelBuffer, 0);
    } @catch (...) { return NULL; }
}

const uint16_t *dn_predict(DN_Control control, void *model, void *buffers) {
    @autoreleasepool {
        @try {
            LestoDenseBuffers *b = (__bridge LestoDenseBuffers *)buffers;
            MLModel *m = (__bridge MLModel *)model;
            if (b && CVPixelBufferUnlockBaseAddress(b->x.pixelBuffer, 0)) return NULL;
            // The prompt may have gone away during the input transpose.
            if (b && control.poll(control.context, dn_now_ns() >= control.deadline_ns)) return NULL;
            // Captures retain both objects. On timeout the predictor discards
            // this pool, never reuses it while the old prediction can write.
            id ok = run(control, ^(Completion finish) {
                if (!b) { finish(nil); return; }
                b->y = makeArray(b->pool, Hidden);
                if (!b->y) { finish(nil); return; }
                MLPredictionOptions *options = [MLPredictionOptions new];
                options.outputBackings = @{@"y":b->y, @"guard":b->stats};
                NSError *err = nil;
                id<MLFeatureProvider> result = [m predictionFromFeatures:b->features options:options error:&err];
                // Comparing array base addresses would lock an output permanently.
                BOOL backed = !err && result &&
                    [result featureValueForName:@"y"].multiArrayValue.pixelBuffer == b->y.pixelBuffer &&
                    [result featureValueForName:@"guard"].multiArrayValue.pixelBuffer == b->stats.pixelBuffer;
                finish(backed ? @YES : nil);
            });
            return ok ? lockBase(b->stats.pixelBuffer, kCVPixelBufferLock_ReadOnly) : NULL;
        } @catch (...) { return NULL; }
    }
}

int dn_finish(void *buffers, DN_Output *accepted) {
    @try {
        LestoDenseBuffers *b = (__bridge LestoDenseBuffers *)buffers;
        if (CVPixelBufferUnlockBaseAddress(b->stats.pixelBuffer, kCVPixelBufferLock_ReadOnly)) return 0;
        if (accepted) {
            CVPixelBufferRef pb = b->y.pixelBuffer;
            void *ptr = lockBase(pb, kCVPixelBufferLock_ReadOnly);
            if (!ptr) return 0;
            *accepted = (DN_Output){ptr, CVPixelBufferRetain(pb)};
        }
        b->y = nil;
        return 1;
    } @catch (...) { return 0; }
}

void dn_return(void *lease) {
    CVPixelBufferRef pb = lease;
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(pb);
}

#ifdef LESTO_DENSE_TEST
int dn_test_output(DN_Output *output) {
    @autoreleasepool {
        __attribute__((objc_precise_lifetime)) MLMultiArray *array = makeArray(NULL, Hidden);
        CVPixelBufferRef pb = array.pixelBuffer;
        uint16_t *data = lockBase(pb, 0);
        if (!data) return 0;
        for (size_t i = 0; i < Width * Hidden; ++i) data[i] = 0x3c00; // half 1
        if (CVPixelBufferUnlockBaseAddress(pb, 0)) return 0;
        data = lockBase(pb, kCVPixelBufferLock_ReadOnly);
        if (!data) return 0;
        *output = (DN_Output){data, CVPixelBufferRetain(pb)};
        return 1;
    }
}
#endif
