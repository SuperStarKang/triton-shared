#ifndef AIMX_GEMM_H_
#define AIMX_GEMM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AIMX_OK = 0,
    AIMX_ERR_INVALID_ARGUMENT = -1,
    AIMX_ERR_DRIVER_INIT = -2,
    AIMX_ERR_ALLOC = -3,
    AIMX_ERR_TRANSFER = -4,
    AIMX_ERR_EXEC = -5,
    AIMX_ERR_UNSUPPORTED_SHAPE = -6,
    AIMX_ERR_SIZE_OVERFLOW = -7
} aimx_status_t;

typedef enum {
    AIMX_BIAS_NONE = 0,
    AIMX_BIAS_SHARED = 1,
    AIMX_BIAS_BATCHED = 2
} aimx_bias_mode_t;

typedef struct {
    int fpga_id;
    int batch;
    int m;
    int k;
    int n;
    int transb;
    aimx_bias_mode_t bias_mode;
} aimx_gemm_config_t;

typedef struct aimx_gemm_plan aimx_gemm_plan_t;

uint16_t aimx_float_to_bf16(float value);
float aimx_bf16_to_float(uint16_t value);

aimx_status_t aimx_init(int fpga_id);

aimx_status_t aimx_gemm_plan_create(const aimx_gemm_config_t *config,
                                    aimx_gemm_plan_t **plan_out);

void aimx_gemm_plan_destroy(aimx_gemm_plan_t *plan);

aimx_status_t aimx_gemm_plan_execute_bf16(aimx_gemm_plan_t *plan,
                                          const uint16_t *a,
                                          const uint16_t *b,
                                          const uint16_t *bias,
                                          uint16_t *c);

aimx_status_t aimx_gemm_plan_execute_f32(aimx_gemm_plan_t *plan,
                                         const float *a,
                                         const float *b,
                                         const float *bias,
                                         float *c);

aimx_status_t aimx_gemm_bf16(const uint16_t *a,
                             const uint16_t *b,
                             const uint16_t *bias,
                             uint16_t *c,
                             const aimx_gemm_config_t *config);

aimx_status_t aimx_gemm_f32(const float *a,
                            const float *b,
                            const float *bias,
                            float *c,
                            const aimx_gemm_config_t *config);

const char *aimx_last_error(void);

/* Per-call execution timing populated by aimx_gemm_plan_execute_*.
 * h2d_ms  : CPU packing + host→FPGA DMA (A, B, bias, C_init)
 * exec_ms : FPGA kernel (_pim_exec)
 * d2h_ms  : FPGA→host DMA + CPU unpack (C)
 * Accumulated over all batch iterations in a single execute call. */
typedef struct {
    double h2d_ms;
    double exec_ms;
    double d2h_ms;
} aimx_exec_timing_t;

/* Returns timing from the most recent aimx_gemm_plan_execute_* call
 * on the calling thread. Must be called after execute and before the
 * next execute on the same thread. */
void aimx_get_last_exec_timing(aimx_exec_timing_t *out);

#ifdef __cplusplus
}
#endif

#endif
