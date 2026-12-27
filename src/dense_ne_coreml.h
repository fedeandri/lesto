#ifndef LESTO_DENSE_NE_COREML_H
#define LESTO_DENSE_NE_COREML_H
#include "coreml_pack.h"

#include <CommonCrypto/CommonDigest.h>

// Only the synchronous waiter calls poll. No callback may borrow the
// service, a CP_Graph, a path string, or the predictor's MLX input.
typedef struct {
    void *context;
    int (*poll)(void *context, int timed_out);
    int lock_fd; // -1 before locking
    int test_stall;
    uint64_t deadline_ns; // absolute, shared with the caller (including queue time)
} DN_Control;

uint64_t dn_now_ns(void);
int dn_supported(void);
int dn_available(DN_Control control);
int dn_compile(DN_Control control, const char *package, const char *destination);
// 1: engine, 0: arithmetic placed elsewhere, -1: failed to inspect.
int dn_plan(DN_Control control, const char *path);
void *dn_load(DN_Control control, const char *path);
void dn_release(DN_Control control, void *object);

void *dn_buffers(DN_Control control);
// Write directly into input, then predict (consumes the input lock).
uint16_t *dn_input(void *buffers);
const uint16_t *dn_predict(DN_Control control, void *model, void *buffers);
// Always finish a successful prediction, even when rejecting it. Only an
// accepted result hands out a lease. Its lifetime follows MLX's last reader.
typedef struct {
    void *data;
    void *lease;
} DN_Output;
int dn_finish(void *buffers, DN_Output *accepted);
void dn_return(void *lease);

// Test build only: lease a real half surface without a checkpoint.
int dn_test_output(DN_Output *output);
// Test build only: change the preferred device of one real arithmetic op.
int dn_test_cpu_step(DN_Control control, const char *path);
#endif
