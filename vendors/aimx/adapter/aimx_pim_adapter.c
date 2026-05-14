/* _GNU_SOURCE enables all GNU/POSIX extensions including clock_gettime / CLOCK_MONOTONIC.
 * _POSIX_C_SOURCE alone is insufficient with -std=c11 on some glibc configurations. */
#define _GNU_SOURCE

#include "pim_adapter_abi.h"

#include "aimx_gemm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* -------------------------------------------------------------------------
 * Constants
 * ------------------------------------------------------------------------- */

#define PIM_VENDOR_AIMX    2u
#define AIMX_BINARY_BF16   "aimx_gemm_bf16_bf16"
#define AIMX_BINARY_F32    "aimx_gemm_f32_f32"
#define AIMX_NUM_BINARIES  2u

/* AiMX PIM hardware processes K in steps of kRegSize(16) * kNumBanks(16) = 256.
 * K must be a multiple of this value, enforced by validate_config() in aimxlib. */
#define AIMX_K_CHUNK 256

/* -------------------------------------------------------------------------
 * Global state
 * ------------------------------------------------------------------------- */

static int g_fpga_id = 0;
static int g_initialized = 0;

/* -------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */

static void set_string(char *dst, size_t dst_size, const char *src) {
  if (!dst || dst_size == 0) return;
  snprintf(dst, dst_size, "%s", src ? src : "");
}

static int env_int(const char *name, int default_val) {
  const char *raw = getenv(name);
  char *end = NULL;
  long val;
  if (!raw || raw[0] == '\0') return default_val;
  val = strtol(raw, &end, 10);
  if (end == raw) return default_val;
  return (int)val;
}

/* Returns elapsed milliseconds between two timespec values. */
static double elapsed_ms(const struct timespec *t0, const struct timespec *t1) {
  double sec  = (double)(t1->tv_sec  - t0->tv_sec);
  double nsec = (double)(t1->tv_nsec - t0->tv_nsec);
  return sec * 1000.0 + nsec / 1.0e6;
}

/* -------------------------------------------------------------------------
 * pim_adapter_init
 * ------------------------------------------------------------------------- */

int pim_adapter_init(const char *vendor_root) {
  aimx_status_t rc;
  (void)vendor_root;  /* AiMX does not use a file-based binary path. */

  g_fpga_id = env_int("AIMX_FPGA_ID", 0);

  rc = aimx_init(g_fpga_id);
  if (rc != AIMX_OK) {
    fprintf(stderr, "[aimx_adapter] aimx_init(fpga_id=%d) failed: %s\n",
            g_fpga_id, aimx_last_error());
    return -1;
  }

  g_initialized = 1;
  return 0;
}

/* -------------------------------------------------------------------------
 * pim_adapter_query_capability
 * ------------------------------------------------------------------------- */

int pim_adapter_query_capability(pim_capability_t *out) {
  if (!out) return -1;
  memset(out, 0, sizeof(*out));
  out->vendor_id                 = PIM_VENDOR_AIMX;
  set_string(out->vendor_name, sizeof(out->vendor_name), "AiMX");
  out->max_workers               = 1u;   /* single FPGA */
  out->max_tasklets_per_worker   = 1u;
  out->worker_local_memory_bytes = 0u;   /* PIM memory is not exposed per-worker */
  out->worker_private_memory_bytes = 0u;
  out->alignment_bytes           = 1u;
  return 0;
}

/* -------------------------------------------------------------------------
 * pim_adapter_query_binaries
 * ------------------------------------------------------------------------- */

int pim_adapter_query_binaries(
    pim_binary_info_t *out,
    uint32_t max_count,
    uint32_t *actual_count) {
  if (actual_count) *actual_count = AIMX_NUM_BINARIES;
  if (!out || max_count == 0) return 0;

  /* --- BF16 → BF16 entry --- */
  memset(&out[0], 0, sizeof(out[0]));
  set_string(out[0].binary_id,    sizeof(out[0].binary_id),    AIMX_BINARY_BF16);
  set_string(out[0].op,           sizeof(out[0].op),           "matmul");
  set_string(out[0].binary_path,  sizeof(out[0].binary_path),  "aimxlib_internal");
  out[0].input_dtype    = (uint32_t)PIM_DTYPE_BF16;
  out[0].weight_dtype   = (uint32_t)PIM_DTYPE_BF16;
  out[0].output_dtype   = (uint32_t)PIM_DTYPE_BF16;
  out[0].input_layouts  = (uint32_t)PIM_LAYOUT_ROW_MAJOR;
  out[0].weight_layouts = (uint32_t)(PIM_LAYOUT_ROW_MAJOR | PIM_LAYOUT_VENDOR_PACKED);
  out[0].output_layouts = (uint32_t)PIM_LAYOUT_ROW_MAJOR;

  if (max_count < 2u) return 0;

  /* --- FP32 → FP32 entry (aimxlib converts to BF16 internally) --- */
  memset(&out[1], 0, sizeof(out[1]));
  set_string(out[1].binary_id,    sizeof(out[1].binary_id),    AIMX_BINARY_F32);
  set_string(out[1].op,           sizeof(out[1].op),           "matmul");
  set_string(out[1].binary_path,  sizeof(out[1].binary_path),  "aimxlib_internal");
  out[1].input_dtype    = (uint32_t)PIM_DTYPE_FP32;
  out[1].weight_dtype   = (uint32_t)PIM_DTYPE_FP32;
  out[1].output_dtype   = (uint32_t)PIM_DTYPE_FP32;
  out[1].input_layouts  = (uint32_t)PIM_LAYOUT_ROW_MAJOR;
  out[1].weight_layouts = (uint32_t)(PIM_LAYOUT_ROW_MAJOR | PIM_LAYOUT_VENDOR_PACKED);
  out[1].output_layouts = (uint32_t)PIM_LAYOUT_ROW_MAJOR;

  return 0;
}

/* -------------------------------------------------------------------------
 * pim_adapter_query_constraints
 * ------------------------------------------------------------------------- */

int pim_adapter_query_constraints(
    const char *binary_id,
    pim_binary_constraints_t *out) {
  if (!binary_id || !out) return -1;
  if (strcmp(binary_id, AIMX_BINARY_BF16) != 0 &&
      strcmp(binary_id, AIMX_BINARY_F32)  != 0) {
    return -1;
  }

  memset(out, 0, sizeof(*out));

  /* M: no hardware constraint, aimxlib handles any positive M. */
  out->min_tile_m = 1;
  out->max_tile_m = 32768;
  out->tile_m_power_of_two = 0u;

  /* N: aimxlib auto-pads to kChunk=4096 internally; caller may use any N. */
  out->min_tile_n = 1;
  out->max_tile_n = 4096;
  out->tile_n_power_of_two = 0u;

  /* K: must be a multiple of kQChunk=256 (= kRegSize×kNumBanks = 16×16).
   * Enforcing power-of-two ≥ 256 is a conservative safe subset:
   * 256, 512, 1024, 2048, ... all satisfy K % 256 == 0. */
  out->min_tile_k = AIMX_K_CHUNK;
  out->max_tile_k = 65536;
  out->tile_k_power_of_two = 1u;

  out->min_worker_count = 1u;
  out->max_worker_count = 1u;

  /* Bit i in supported_tasklets_mask means tasklet count i is supported.
   * AiMX uses a single tasklet per call. */
  out->supported_tasklets_mask = 1u << 1;

  out->requires_aligned_buffers = 0u;
  out->alignment_bytes = 1u;

  return 0;
}

/* -------------------------------------------------------------------------
 * pim_adapter_launch_matmul
 * ------------------------------------------------------------------------- */

int pim_adapter_launch_matmul(
    void *a,
    void *b,
    void *c,
    const pim_launch_plan_t *plan,
    pim_call_stats_t *out_stats) {
  aimx_gemm_config_t cfg;
  aimx_gemm_plan_t *aimx_plan = NULL;
  aimx_status_t rc;
  struct timespec t0, t_exec, t1;
  int is_bf16;

  if (!a || !b || !c || !plan) return -1;

  is_bf16 = (strcmp(plan->binary_id, AIMX_BINARY_BF16) == 0);
  if (!is_bf16 && strcmp(plan->binary_id, AIMX_BINARY_F32) != 0) {
    fprintf(stderr, "[aimx_adapter] unknown binary_id: %s\n", plan->binary_id);
    return -2;
  }

  if (plan->k % AIMX_K_CHUNK != 0) {
    fprintf(stderr, "[aimx_adapter] K=%lld is not a multiple of %d\n",
            (long long)plan->k, AIMX_K_CHUNK);
    return -3;
  }

  memset(&cfg, 0, sizeof(cfg));
  cfg.fpga_id   = g_fpga_id;
  cfg.batch     = 1;
  cfg.m         = (int)plan->m;
  cfg.k         = (int)plan->k;
  cfg.n         = (int)plan->n;
  cfg.transb    = 0;
  cfg.bias_mode = AIMX_BIAS_NONE;

  /* t0: plan_create 시작 (weight 패킹·FPGA 설정 포함) */
  clock_gettime(CLOCK_MONOTONIC, &t0);

  rc = aimx_gemm_plan_create(&cfg, &aimx_plan);
  if (rc != AIMX_OK) {
    fprintf(stderr, "[aimx_adapter] aimx_gemm_plan_create failed: %s\n",
            aimx_last_error());
    return -4;
  }

  /* t_exec: plan_execute 시작 (h2d + FPGA compute + d2h; aimxlib이 분리 불가) */
  clock_gettime(CLOCK_MONOTONIC, &t_exec);

  if (is_bf16) {
    rc = aimx_gemm_plan_execute_bf16(
        aimx_plan,
        (const uint16_t *)a,
        (const uint16_t *)b,
        NULL,
        (uint16_t *)c);
  } else {
    rc = aimx_gemm_plan_execute_f32(
        aimx_plan,
        (const float *)a,
        (const float *)b,
        NULL,
        (float *)c);
  }

  /* t1: plan_execute 완료 */
  clock_gettime(CLOCK_MONOTONIC, &t1);

  aimx_gemm_plan_destroy(aimx_plan);

  if (rc != AIMX_OK) {
    fprintf(stderr, "[aimx_adapter] execute failed: %s\n", aimx_last_error());
    return -5;
  }

  if (out_stats) {
    aimx_exec_timing_t exec_timing;
    aimx_get_last_exec_timing(&exec_timing);

    size_t elem_bytes = is_bf16 ? sizeof(uint16_t) : sizeof(float);
    memset(out_stats, 0, sizeof(*out_stats));
    /* pack_ms   : plan_create — PIM 메모리 할당, ISA 생성, code DMA
     * h2d_ms   : execute 내 h2d — CPU 패킹 + A/B/bias/C_init → FPGA DMA
     * compute_ms: execute 내 _pim_exec — 순수 FPGA 연산 시간
     * d2h_ms   : execute 내 d2h — FPGA → host DMA + CPU unpack
     * total_ms : pack_ms + h2d_ms + compute_ms + d2h_ms */
    out_stats->pack_ms    = elapsed_ms(&t0, &t_exec);
    out_stats->h2d_ms     = exec_timing.h2d_ms;
    out_stats->compute_ms = exec_timing.exec_ms;
    out_stats->d2h_ms     = exec_timing.d2h_ms;
    out_stats->total_ms   = elapsed_ms(&t0, &t1);
    out_stats->h2d_bytes  = (uint64_t)((plan->m * plan->k + plan->k * plan->n) * (int64_t)elem_bytes);
    out_stats->d2h_bytes  = (uint64_t)(plan->m * plan->n * (int64_t)elem_bytes);
    out_stats->worker_count = 1u;
    out_stats->waves        = 1u;
  }

  return 0;
}

/* -------------------------------------------------------------------------
 * pim_adapter_finalize
 * ------------------------------------------------------------------------- */

void pim_adapter_finalize(void) {
  /* aimxlib does not expose a teardown function; driver cleanup happens
   * when the process exits and the driver fd is closed. */
  g_initialized = 0;
}
