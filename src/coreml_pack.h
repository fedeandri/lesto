#ifndef COREML_PACK_H
#define COREML_PACK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Build coreml_pack.m with ARC, Foundation and CoreML, targeting macOS 15.
// All pointers are borrowed until return. Names are unique ASCII identifiers.
// Shapes are positive, static, row major (rank 1..5, or 0 for scalar constants).
enum { CP_FP16 = 10, CP_INT32 = 23 };
typedef struct {
    const char *name;
    uint32_t type, rank;
    uint32_t dims[5];
} CP_Tensor;

// Supply exactly one of data or fill. Return the number of bytes actually
// filled (short = failure). Blobs are stored in constant-list order.
// Calls are synchronous in increasing byte order within each blob
// from offset zero, at most 64 KiB each. All tensor bytes are little endian.
typedef size_t (*CP_Fill)(void *context, uint64_t offset, void *buffer, size_t count);
typedef struct {
    CP_Tensor tensor;
    uint64_t bytes;
    const void *data;
    CP_Fill fill;
    void *context;
    int blob;  // 1: weight.bin (fp16 only); 0: inline, data only
} CP_Constant;

// Inputs are references to graph inputs, constants or earlier outputs.
// All data tensors are fp16. Positional signatures:
//   conv(x, weight)              NCHW, OIHW, valid, unit strides/dilations, groups=1
//   abs(x), relu(x), clip(x, alpha, beta)   alpha and beta: fp16 scalar constants
//   mul/add/sub/maximum/real_div(x, y)     broadcast
//   reduce_max/reduce_sum(x, axes)         int32 vector constant; preserve rank
//                                         or drop reduced axes for reduce_sum
//   reshape(x, shape)                     positive int32 vector constant
//   concat(axis, value, value, ...)       int32 scalar constant, no interleave
// Names starting cp_ are reserved for synthesized constant arguments.
typedef struct {
    const char *kind;
    CP_Tensor output;
    const char *const *inputs;
    size_t input_count;
} CP_Op;

typedef struct {
    const CP_Tensor *inputs;
    size_t input_count;
    const CP_Constant *constants;
    size_t constant_count;
    const CP_Op *ops;
    size_t op_count;
    const char *const *outputs;
    size_t output_count;
} CP_Graph;

enum { CP_OK, CP_INVALID, CP_IO, CP_COMPILE, CP_EXCEPTION };
typedef struct {
    double write_s, compile_s;
    uint64_t package_bytes, weight_bytes;
    char message[512];
} CP_Result;

// Synchronous; call on a worker thread. destination is a new UTF-8 path
// in an existing folder. .mlmodelc publishes only the compiled model;
// .mlpackage publishes just the source package for inspection. Never
// replaces an existing item. Returns CP_OK or an error and one-line message.
int cp_build(const CP_Graph *graph, const char *destination, CP_Result *result);

#ifdef __cplusplus
}
#endif
#endif
