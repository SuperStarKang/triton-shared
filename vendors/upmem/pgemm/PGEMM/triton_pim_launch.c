#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../support/triton_pim_launch.h"

#ifdef __cplusplus
extern "C" {
#endif
#include <dpu.h>
#include <dpu_log.h>
#ifdef __cplusplus
}
#endif

#include "../support/common.h"

#ifndef DPU_ASSERT
#define DPU_ASSERT(x)                                                     \
  do {                                                                    \
    dpu_error_t _err = (x);                                               \
    if (_err != DPU_OK) {                                                 \
      return -1;                                                          \
    }                                                                     \
  } while (0)
#endif

static struct dpu_set_t g_dpu_set;
static uint32_t g_nr_of_dpus = 0;
static int g_dpu_loaded = 0;
static char g_dpu_binary_path[512];
static uint64_t g_xfer_to_bytes = 0;
static uint64_t g_xfer_from_bytes = 0;
static uint64_t g_launch_count = 0;
static uint64_t g_call_count = 0;

typedef struct {
  uint32_t pid_m;
  uint32_t pid_n;
  uint32_t rows;
  uint32_t cols;
} host_task_info_t;

static int _log_stats_mode(void) {
  static int mode = -1;
  if (mode >= 0) {
    return mode;
  }
  {
    const char* env = getenv("TRITON_PIM_LOG_STATS");
    if (!env || env[0] == '\0' || strcmp(env, "0") == 0) {
      mode = 0;
    } else if (strcmp(env, "summary") == 0 || strcmp(env, "2") == 0) {
      mode = 2;
    } else {
      mode = 1;
    }
  }
  return mode;
}

static void _log_stats_add(uint64_t to_bytes, uint64_t from_bytes, uint64_t launches) {
  if (_log_stats_mode() == 0) {
    return;
  }
  g_xfer_to_bytes += to_bytes;
  g_xfer_from_bytes += from_bytes;
  g_launch_count += launches;
  g_call_count += 1;
}

static void _log_stats_print_summary_call(uint64_t to_bytes,
                                          uint64_t from_bytes,
                                          uint64_t launches,
                                          uint32_t active_dpus,
                                          uint32_t tasks_per_dpu,
                                          uint32_t bm,
                                          uint32_t bn,
                                          uint32_t bk,
                                          uint32_t waves,
                                          double call_elapsed_ms,
                                          double pack_ms,
                                          double to_ms,
                                          double launch_ms,
                                          double from_ms,
                                          double scatter_ms,
                                          double compute_ms) {
  if (_log_stats_mode() != 2) {
    return;
  }
  fprintf(stdout,
          "[PIM stats summary] call_to=%llu bytes, call_from=%llu bytes, call_launches=%llu, "
          "active_dpus=%u, tasks_per_dpu=%u, bm=%u, bn=%u, bk=%u, waves=%u, "
          "call_ms=%.3f, pack_ms=%.3f, to_ms=%.3f, launch_ms=%.3f, from_ms=%.3f, scatter_ms=%.3f, compute_ms=%.3f\n",
          (unsigned long long)to_bytes,
          (unsigned long long)from_bytes,
          (unsigned long long)launches,
          active_dpus,
          tasks_per_dpu,
          bm,
          bn,
          bk,
          waves,
          call_elapsed_ms,
          pack_ms,
          to_ms,
          launch_ms,
          from_ms,
          scatter_ms,
          compute_ms);
}

static void _log_stats_print(const char* tag,
                             uint64_t to_bytes,
                             uint64_t from_bytes,
                             uint64_t launches,
                             uint32_t active_dpus,
                             uint32_t bm,
                             uint32_t bn,
                             uint32_t bk,
                             uint32_t waves) {
  if (_log_stats_mode() != 1) {
    return;
  }
  fprintf(stdout,
          "[PIM stats] %s: to=%llu bytes, from=%llu bytes, launches=%llu, active_dpus=%u, bm=%u, bn=%u, bk=%u, waves=%u\n",
          tag,
          (unsigned long long)to_bytes,
          (unsigned long long)from_bytes,
          (unsigned long long)launches,
          active_dpus,
          bm,
          bn,
          bk,
          waves);
}

static uint32_t pim_ceil_div(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

static double now_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0.0;
  }
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static uint32_t align8_u32(uint32_t x) {
  return (x + 7u) & ~7u;
}

static int find_pid_n_index(const uint32_t* pid_n_list, uint32_t count, uint32_t pid_n) {
  uint32_t i;
  for (i = 0; i < count; ++i) {
    if (pid_n_list[i] == pid_n) {
      return (int)i;
    }
  }
  return -1;
}

static int find_pid_m_index(const uint32_t* pid_m_list, uint32_t count, uint32_t pid_m) {
  uint32_t i;
  for (i = 0; i < count; ++i) {
    if (pid_m_list[i] == pid_m) {
      return (int)i;
    }
  }
  return -1;
}

// ---------------------------------------------------------------------------
// Prepacked-B registry
// ---------------------------------------------------------------------------

#define PIM_MAX_PACKED_TENSORS 16

typedef struct {
  const void*              orig;
  const pim_packed_tensor_t* packed;
} _pim_packed_reg_t;

static _pim_packed_reg_t g_packed_reg[PIM_MAX_PACKED_TENSORS];
static uint32_t g_packed_reg_count = 0;

static const pim_packed_tensor_t* _lookup_packed_b(const T* orig) {
  uint32_t i;
  for (i = 0; i < g_packed_reg_count; ++i) {
    if (g_packed_reg[i].orig == (const void*)orig) {
      return g_packed_reg[i].packed;
    }
  }
  return NULL;
}

void pim_register_packed_b(const T* orig, const pim_packed_tensor_t* packed) {
  uint32_t i;
  /* Update existing entry if present. */
  for (i = 0; i < g_packed_reg_count; ++i) {
    if (g_packed_reg[i].orig == (const void*)orig) {
      g_packed_reg[i].packed = packed;
      return;
    }
  }
  if (g_packed_reg_count < PIM_MAX_PACKED_TENSORS) {
    g_packed_reg[g_packed_reg_count].orig   = (const void*)orig;
    g_packed_reg[g_packed_reg_count].packed = packed;
    g_packed_reg_count += 1;
  }
}

void pim_unregister_packed_b(const T* orig) {
  uint32_t i;
  for (i = 0; i < g_packed_reg_count; ++i) {
    if (g_packed_reg[i].orig == (const void*)orig) {
      /* Swap with last entry and shrink. */
      g_packed_reg[i] = g_packed_reg[g_packed_reg_count - 1];
      g_packed_reg_count -= 1;
      return;
    }
  }
}

int pim_prepack_b(const T* B, uint32_t N, uint32_t K, pim_packed_tensor_t* out) {
  size_t bytes = (size_t)N * (size_t)K * sizeof(T);
  T* data;
  uint32_t n, k;
  if (!B || !out || N == 0 || K == 0) {
    return -1;
  }
  data = (T*)malloc(bytes);
  if (!data) {
    return -1;
  }
  /* Transpose: data[n*K + k] = B[k*N + n] */
  for (n = 0; n < N; ++n) {
    for (k = 0; k < K; ++k) {
      data[(size_t)n * (size_t)K + (size_t)k] = B[(size_t)k * (size_t)N + (size_t)n];
    }
  }
  out->data = data;
  out->N    = N;
  out->K    = K;
  return 0;
}

void pim_free_packed_tensor(pim_packed_tensor_t* packed) {
  if (packed && packed->data) {
    free(packed->data);
    packed->data = NULL;
  }
}

/* Pack `cols` columns of B[K x N] into DPU MRAM layout (column-major).
 * Only the K-slice [k0 .. k0+actual_bk) is transferred.
 * Destination: dst[n*actual_bk + k] for column n, element k. */
static void _pack_b_tile(uint8_t* dst,
                         const T* B,
                         const pim_packed_tensor_t* packed_b,
                         uint32_t pid_n, uint32_t BN,
                         uint32_t N, uint32_t K,
                         uint32_t k0, uint32_t actual_bk,
                         uint32_t cols, int transb) {
  uint32_t n;
  for (n = 0; n < cols; ++n) {
    uint32_t global_n = pid_n * BN + n;
    T* dst_col = (T*)(void*)(dst + (size_t)n * (size_t)actual_bk * sizeof(T));
    if (packed_b) {
      /* Prepacked col-major buffer: packed_b->data[global_n*K + k]. */
      const T* src_col = (const T*)packed_b->data + (size_t)global_n * (size_t)K + (size_t)k0;
      memcpy(dst_col, src_col, (size_t)actual_bk * sizeof(T));
    } else if (transb) {
      const T* src_col = B + (size_t)global_n * (size_t)K + (size_t)k0;
      memcpy(dst_col, src_col, (size_t)actual_bk * sizeof(T));
    } else {
      uint32_t k;
      for (k = 0; k < actual_bk; ++k) {
        dst_col[k] = B[(size_t)(k0 + k) * (size_t)N + (size_t)global_n];
      }
    }
  }
}

int triton_pim_init(const char* dpu_binary_path, uint32_t nr_of_dpus) {
  if (g_dpu_loaded && g_nr_of_dpus == nr_of_dpus &&
      strncmp(g_dpu_binary_path, dpu_binary_path, sizeof(g_dpu_binary_path)) == 0) {
    return 0;
  }

  if (g_dpu_loaded) {
    DPU_ASSERT(dpu_free(g_dpu_set));
    g_dpu_loaded = 0;
  }

  DPU_ASSERT(dpu_alloc(nr_of_dpus, NULL, &g_dpu_set));
  DPU_ASSERT(dpu_load(g_dpu_set, dpu_binary_path, NULL));

  g_nr_of_dpus = nr_of_dpus;
  strncpy(g_dpu_binary_path, dpu_binary_path, sizeof(g_dpu_binary_path) - 1);
  g_dpu_binary_path[sizeof(g_dpu_binary_path) - 1] = '\0';
  g_dpu_loaded = 1;
  return 0;
}

void triton_pim_finalize(void) {
  if (g_dpu_loaded) {
    dpu_free(g_dpu_set);
    g_dpu_loaded = 0;
  }
  if (_log_stats_mode() == 2 && g_call_count > 0) {
    fprintf(stdout,
            "[PIM stats summary] calls=%llu, launches=%llu, to=%llu bytes, from=%llu bytes\n",
            (unsigned long long)g_call_count,
            (unsigned long long)g_launch_count,
            (unsigned long long)g_xfer_to_bytes,
            (unsigned long long)g_xfer_from_bytes);
  }
  g_xfer_to_bytes = 0;
  g_xfer_from_bytes = 0;
  g_launch_count = 0;
  g_call_count = 0;
}

int triton_pim_kernel_launch(
    T* A,
    T* B,
    T2* C,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t grid_m,
    uint32_t grid_n,
    const char* dpu_binary_path,
    const pim_runtime_plan_t* plan,
    pim_call_stats_t* out_stats) {
  /* Extract per-call parameters from the plan struct. */
  uint32_t BM, BK, BN;
  uint32_t transb;
  uint32_t schedule_policy;
  int32_t reuse_policy;
  const pim_packed_tensor_t* packed_b;
  uint32_t bk_chunk;
  uint32_t num_k_chunks;

  uint32_t total_tiles;
  uint32_t active_dpus;
  uint32_t* dpu_task_counts = NULL;
  uint32_t* dpu_task_cursor = NULL;
  host_task_info_t* task_table = NULL;
  uint32_t max_tasks_per_dpu = 0;
  uint32_t max_tasks_wave;
  uint32_t wave_count;
  uint32_t wave_idx;
  dpu_arguments_t* input_args = NULL;
  uint32_t* wave_task_counts = NULL;
  uint32_t* wave_desc_bytes = NULL;
  uint32_t* wave_a_bytes = NULL;
  uint32_t* wave_b_bytes = NULL;
  uint32_t* wave_c_bytes = NULL;
  pim_task_desc_t* wave_desc_host = NULL;
  uint32_t* unique_pid_n = NULL;
  uint32_t* unique_b_offset = NULL;
  uint32_t* task_b_slot = NULL;
  uint32_t* unique_pid_m = NULL;
  uint32_t* unique_a_offset = NULL;
  uint32_t* task_a_slot = NULL;
  uint32_t scratch_count = 0;
  uint64_t total_to_bytes_acc = 0;
  uint64_t total_from_bytes_acc = 0;
  uint64_t pack_bytes_acc = 0;   /* A+B data bytes packed (excl. args/desc) */
  uint64_t launches_acc = 0;
  double call_start_ms = now_ms();
  double call_elapsed_ms = 0.0;
  double phase_pack_ms = 0.0;
  double phase_to_ms = 0.0;
  double phase_launch_ms = 0.0;
  double phase_from_ms = 0.0;
  double phase_scatter_ms = 0.0;
  double phase_compute_ms = 0.0;

  const uint64_t mram_budget = 64ull * 1024ull * 1024ull;
  const uint64_t mram_guard = 1ull * 1024ull * 1024ull;

#define FREE_WAVE_SCRATCH()              \
  do {                                    \
    free(unique_pid_n);                   \
    free(unique_b_offset);                \
    free(task_b_slot);                    \
    free(unique_pid_m);                   \
    free(unique_a_offset);                \
    free(task_a_slot);                    \
  } while (0)

  if (!A || !B || !C || !dpu_binary_path || !plan) {
    return -1;
  }

  /* Unpack plan fields into local variables used by the rest of the function. */
  BM = (uint32_t)plan->common.tile_m;
  BK = (uint32_t)plan->common.tile_k;
  BN = (uint32_t)plan->common.tile_n;
  active_dpus = plan->upmem.active_dpus;
  transb = 0; /* always row-major in the current MLIR/UPMEM path */
  schedule_policy = (plan->upmem.wave_policy != 0)
                    ? (uint32_t)plan->upmem.wave_policy
                    : PIM_SCHED_GLOBAL_TILE_STATIC;
  reuse_policy = plan->upmem.reuse_policy;
  /* If B was pre-packed via pim_register_packed_b(), use it to avoid the
   * per-wave column-extraction loop (replaces it with a memcpy). */
  packed_b = _lookup_packed_b(B);

  /* K-chunk parameters: split K into bk_chunk-sized slices so MRAM per task
   * uses bk_chunk * (rows + cols) bytes instead of K * (rows + cols).
   * bk_chunk == 0 or >= K means no splitting (single pass, existing behavior). */
  bk_chunk = (plan->upmem.bk_chunk > 0 && plan->upmem.bk_chunk < K)
             ? plan->upmem.bk_chunk : K;
  num_k_chunks = pim_ceil_div(K, bk_chunk);

  if (M == 0 || N == 0 || K == 0 || BM == 0 || BN == 0 || BK == 0) {
    return -1;
  }

  if (schedule_policy != PIM_SCHED_GLOBAL_TILE_STATIC) {
    return -1;
  }

  /* Use grid dimensions provided by the Triton frontend (from the grid lambda).
   * Fall back to computing them when not provided (grid_m == 0 || grid_n == 0). */
  if (grid_m == 0) {
    grid_m = pim_ceil_div(M, BM);
  }
  if (grid_n == 0) {
    grid_n = pim_ceil_div(N, BN);
  }
  if (grid_m == 0 || grid_n == 0) {
    return -1;
  }

  if ((uint64_t)grid_m * (uint64_t)grid_n > UINT32_MAX) {
    return -1;
  }
  total_tiles = grid_m * grid_n;

  if (triton_pim_init(dpu_binary_path, active_dpus) != 0) {
    return -1;
  }

  dpu_task_counts = (uint32_t*)calloc(active_dpus, sizeof(uint32_t));
  dpu_task_cursor = (uint32_t*)calloc(active_dpus, sizeof(uint32_t));
  if (!dpu_task_counts || !dpu_task_cursor) {
    free(dpu_task_counts);
    free(dpu_task_cursor);
    return -1;
  }

  {
    uint32_t tile_id;
    for (tile_id = 0; tile_id < total_tiles; ++tile_id) {
      uint32_t pid_m_c = tile_id / grid_n;
      uint32_t pid_n_c = tile_id % grid_n;
      uint32_t owner;
      if (reuse_policy == PIM_REUSE_POLICY_REUSE_B)
        owner = pid_n_c % active_dpus;
      else if (reuse_policy == PIM_REUSE_POLICY_REUSE_A)
        owner = pid_m_c % active_dpus;
      else
        owner = tile_id % active_dpus;
      dpu_task_counts[owner] += 1;
    }
  }

  {
    uint32_t i;
    for (i = 0; i < active_dpus; ++i) {
      if (dpu_task_counts[i] > max_tasks_per_dpu) {
        max_tasks_per_dpu = dpu_task_counts[i];
      }
    }
  }

  if (max_tasks_per_dpu == 0) {
    free(dpu_task_counts);
    free(dpu_task_cursor);
    return 0;
  }

  task_table = (host_task_info_t*)calloc((size_t)active_dpus * (size_t)max_tasks_per_dpu,
                                         sizeof(host_task_info_t));
  if (!task_table) {
    free(dpu_task_counts);
    free(dpu_task_cursor);
    return -1;
  }

  if (reuse_policy == PIM_REUSE_POLICY_REUSE_B) {
    /* Outer loop on pid_n: tiles with the same pid_n land on the same DPU,
     * enabling B dedup within each wave. */
    uint32_t pid_n_f;
    for (pid_n_f = 0; pid_n_f < grid_n; ++pid_n_f) {
      uint32_t owner = pid_n_f % active_dpus;
      uint32_t pid_m_f;
      for (pid_m_f = 0; pid_m_f < grid_m; ++pid_m_f) {
        uint32_t pos = dpu_task_cursor[owner]++;
        host_task_info_t* task =
            task_table + (size_t)owner * (size_t)max_tasks_per_dpu + (size_t)pos;
        task->pid_m = pid_m_f;
        task->pid_n = pid_n_f;
        task->rows = (pid_m_f + 1u == grid_m) ? (M - pid_m_f * BM) : BM;
        task->cols = (pid_n_f + 1u == grid_n) ? (N - pid_n_f * BN) : BN;
      }
    }
  } else if (reuse_policy == PIM_REUSE_POLICY_REUSE_A) {
    /* Outer loop on pid_m: tiles with the same pid_m land on the same DPU,
     * enabling A dedup within each wave. */
    uint32_t pid_m_f;
    for (pid_m_f = 0; pid_m_f < grid_m; ++pid_m_f) {
      uint32_t owner = pid_m_f % active_dpus;
      uint32_t pid_n_f;
      for (pid_n_f = 0; pid_n_f < grid_n; ++pid_n_f) {
        uint32_t pos = dpu_task_cursor[owner]++;
        host_task_info_t* task =
            task_table + (size_t)owner * (size_t)max_tasks_per_dpu + (size_t)pos;
        task->pid_m = pid_m_f;
        task->pid_n = pid_n_f;
        task->rows = (pid_m_f + 1u == grid_m) ? (M - pid_m_f * BM) : BM;
        task->cols = (pid_n_f + 1u == grid_n) ? (N - pid_n_f * BN) : BN;
      }
    }
  } else {
    /* Default round-robin fill. */
    uint32_t tile_id;
    for (tile_id = 0; tile_id < total_tiles; ++tile_id) {
      uint32_t owner = tile_id % active_dpus;
      uint32_t pos = dpu_task_cursor[owner]++;
      uint32_t pid_m = tile_id / grid_n;
      uint32_t pid_n = tile_id % grid_n;
      host_task_info_t* task =
          task_table + (size_t)owner * (size_t)max_tasks_per_dpu + (size_t)pos;
      task->pid_m = pid_m;
      task->pid_n = pid_n;
      task->rows = (pid_m + 1u == grid_m) ? (M - pid_m * BM) : BM;
      task->cols = (pid_n + 1u == grid_n) ? (N - pid_n * BN) : BN;
    }
  }

  {
    uint64_t desc_max = (uint64_t)align8_u32((uint32_t)sizeof(pim_task_desc_t));
    /* Use bk_chunk for MRAM sizing: with K-chunking each task only needs
     * bk_chunk (not K) rows of A/B in MRAM at once, allowing more tasks/wave. */
    uint64_t a_max = (uint64_t)align8_u32((uint32_t)((uint64_t)BM * (uint64_t)bk_chunk * sizeof(T)));
    uint64_t b_max = (uint64_t)align8_u32((uint32_t)((uint64_t)BN * (uint64_t)bk_chunk * sizeof(T)));
    uint64_t c_max = (uint64_t)align8_u32((uint32_t)((uint64_t)BM * (uint64_t)BN * sizeof(T2)));
    uint64_t per_task_max = desc_max + a_max + b_max + c_max;
    uint64_t cap;

    if (per_task_max == 0 || per_task_max > (mram_budget - mram_guard)) {
      free(dpu_task_counts);
      free(dpu_task_cursor);
      free(task_table);
      return -1;
    }

    cap = (mram_budget - mram_guard) / per_task_max;
    if (cap == 0) {
      cap = 1;
    }
    if (cap > max_tasks_per_dpu) {
      cap = max_tasks_per_dpu;
    }
    if (cap > UINT32_MAX) {
      cap = UINT32_MAX;
    }
    max_tasks_wave = (uint32_t)cap;
  }

  if (max_tasks_wave == 0) {
    max_tasks_wave = 1;
  }
  wave_count = pim_ceil_div(max_tasks_per_dpu, max_tasks_wave);

  input_args = (dpu_arguments_t*)malloc((size_t)g_nr_of_dpus * sizeof(dpu_arguments_t));
  wave_task_counts = (uint32_t*)malloc((size_t)g_nr_of_dpus * sizeof(uint32_t));
  wave_desc_bytes = (uint32_t*)malloc((size_t)g_nr_of_dpus * sizeof(uint32_t));
  wave_a_bytes = (uint32_t*)malloc((size_t)g_nr_of_dpus * sizeof(uint32_t));
  wave_b_bytes = (uint32_t*)malloc((size_t)g_nr_of_dpus * sizeof(uint32_t));
  wave_c_bytes = (uint32_t*)malloc((size_t)g_nr_of_dpus * sizeof(uint32_t));
  wave_desc_host = (pim_task_desc_t*)malloc((size_t)g_nr_of_dpus *
                                            (size_t)max_tasks_wave *
                                            sizeof(pim_task_desc_t));
  scratch_count = (max_tasks_wave == 0) ? 1u : max_tasks_wave;
  unique_pid_n = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  unique_b_offset = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  task_b_slot = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  unique_pid_m = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  unique_a_offset = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  task_a_slot = (uint32_t*)malloc((size_t)scratch_count * sizeof(uint32_t));
  if (!input_args || !wave_task_counts || !wave_desc_bytes || !wave_a_bytes ||
      !wave_b_bytes || !wave_c_bytes || !wave_desc_host ||
      !unique_pid_n || !unique_b_offset || !task_b_slot ||
      !unique_pid_m || !unique_a_offset || !task_a_slot) {
    free(dpu_task_counts);
    free(dpu_task_cursor);
    free(task_table);
    free(input_args);
    free(wave_task_counts);
    free(wave_desc_bytes);
    free(wave_a_bytes);
    free(wave_b_bytes);
    free(wave_c_bytes);
    free(wave_desc_host);
    FREE_WAVE_SCRATCH();
    return -1;
  }

  for (wave_idx = 0; wave_idx < wave_count; ++wave_idx) {
    double phase_t0;
    double phase_t1;
    uint32_t desc_xfer_len = 0;
    uint32_t a_xfer_len = 0;
    uint32_t b_xfer_len = 0;
    uint32_t c_xfer_len = 0;
    uint32_t desc_region_offset = 0;
    uint32_t a_region_offset;
    uint32_t b_region_offset;
    uint32_t c_region_offset;
    uint64_t mram_need;
    uint8_t* desc_xfer = NULL;
    uint8_t* A_xfer = NULL;
    uint8_t* B_xfer = NULL;
    uint8_t* C_recv = NULL;
    uint32_t i;

    phase_t0 = now_ms();
    memset(wave_task_counts, 0, (size_t)g_nr_of_dpus * sizeof(uint32_t));
    memset(wave_desc_bytes, 0, (size_t)g_nr_of_dpus * sizeof(uint32_t));
    memset(wave_a_bytes, 0, (size_t)g_nr_of_dpus * sizeof(uint32_t));
    memset(wave_b_bytes, 0, (size_t)g_nr_of_dpus * sizeof(uint32_t));
    memset(wave_c_bytes, 0, (size_t)g_nr_of_dpus * sizeof(uint32_t));
    memset(wave_desc_host, 0,
           (size_t)g_nr_of_dpus * (size_t)max_tasks_wave * sizeof(pim_task_desc_t));

    for (i = 0; i < g_nr_of_dpus; ++i) {
      uint32_t start = wave_idx * max_tasks_wave;
      uint32_t count = 0;
      uint32_t t;
      uint64_t a_bytes = 0;
      uint64_t b_bytes = 0;
      uint64_t c_bytes = 0;

      if (start < dpu_task_counts[i]) {
        count = dpu_task_counts[i] - start;
        if (count > max_tasks_wave) {
          count = max_tasks_wave;
        }
      }
      wave_task_counts[i] = count;

      for (t = 0; t < count; ++t) {
        const host_task_info_t* task = task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)t;
        uint32_t prev;
        c_bytes += align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)task->cols * sizeof(T2)));
        if (reuse_policy == PIM_REUSE_POLICY_REUSE_A) {
          /* A dedup: count unique pid_m; B is always unique per task. */
          int seen_m = 0;
          for (prev = 0; prev < t; ++prev) {
            const host_task_info_t* prev_task =
                task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)prev;
            if (prev_task->pid_m == task->pid_m) {
              seen_m = 1;
              break;
            }
          }
          if (!seen_m) {
            a_bytes += align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)bk_chunk * sizeof(T)));
          }
          b_bytes += align8_u32((uint32_t)((uint64_t)task->cols * (uint64_t)bk_chunk * sizeof(T)));
        } else {
          /* Default / REUSE_B: A always unique, B deduped by pid_n. */
          int seen_n = 0;
          a_bytes += align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)bk_chunk * sizeof(T)));
          for (prev = 0; prev < t; ++prev) {
            const host_task_info_t* prev_task =
                task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)prev;
            if (prev_task->pid_n == task->pid_n) {
              seen_n = 1;
              break;
            }
          }
          if (!seen_n) {
            b_bytes += align8_u32((uint32_t)((uint64_t)task->cols * (uint64_t)bk_chunk * sizeof(T)));
          }
        }
      }

      wave_desc_bytes[i] = align8_u32((uint32_t)((uint64_t)count * sizeof(pim_task_desc_t)));
      if (a_bytes > UINT32_MAX || b_bytes > UINT32_MAX || c_bytes > UINT32_MAX) {
        free(dpu_task_counts);
        free(dpu_task_cursor);
        free(task_table);
        free(input_args);
        free(wave_task_counts);
        free(wave_desc_bytes);
        free(wave_a_bytes);
        free(wave_b_bytes);
        free(wave_c_bytes);
        free(wave_desc_host);
        FREE_WAVE_SCRATCH();
        return -1;
      }
      wave_a_bytes[i] = (uint32_t)a_bytes;
      wave_b_bytes[i] = (uint32_t)b_bytes;
      wave_c_bytes[i] = (uint32_t)c_bytes;

      if (wave_desc_bytes[i] > desc_xfer_len) {
        desc_xfer_len = wave_desc_bytes[i];
      }
      if (wave_a_bytes[i] > a_xfer_len) {
        a_xfer_len = wave_a_bytes[i];
      }
      if (wave_b_bytes[i] > b_xfer_len) {
        b_xfer_len = wave_b_bytes[i];
      }
      if (wave_c_bytes[i] > c_xfer_len) {
        c_xfer_len = wave_c_bytes[i];
      }
    }

    a_region_offset = align8_u32(desc_xfer_len);
    b_region_offset = a_region_offset + align8_u32(a_xfer_len);
    c_region_offset = b_region_offset + align8_u32(b_xfer_len);

    mram_need = (uint64_t)c_region_offset + (uint64_t)align8_u32(c_xfer_len) + mram_guard;
    if (mram_need > mram_budget) {
      free(dpu_task_counts);
      free(dpu_task_cursor);
      free(task_table);
      free(input_args);
      free(wave_task_counts);
      free(wave_desc_bytes);
      free(wave_a_bytes);
      free(wave_b_bytes);
      free(wave_c_bytes);
      free(wave_desc_host);
      FREE_WAVE_SCRATCH();
      return -1;
    }

    if (desc_xfer_len == 0) {
      desc_xfer_len = 8;
    }
    if (a_xfer_len == 0) {
      a_xfer_len = 8;
    }
    if (b_xfer_len == 0) {
      b_xfer_len = 8;
    }
    if (c_xfer_len == 0) {
      c_xfer_len = 8;
    }

    desc_xfer = (uint8_t*)malloc((size_t)g_nr_of_dpus * (size_t)desc_xfer_len);
    A_xfer = (uint8_t*)malloc((size_t)g_nr_of_dpus * (size_t)a_xfer_len);
    B_xfer = (uint8_t*)malloc((size_t)g_nr_of_dpus * (size_t)b_xfer_len);
    C_recv = (uint8_t*)malloc((size_t)g_nr_of_dpus * (size_t)c_xfer_len);
    if (!desc_xfer || !A_xfer || !B_xfer || !C_recv) {
      free(desc_xfer);
      free(A_xfer);
      free(B_xfer);
      free(C_recv);
      free(dpu_task_counts);
      free(dpu_task_cursor);
      free(task_table);
      free(input_args);
      free(wave_task_counts);
      free(wave_desc_bytes);
      free(wave_a_bytes);
      free(wave_b_bytes);
      free(wave_c_bytes);
      free(wave_desc_host);
      FREE_WAVE_SCRATCH();
      return -1;
    }

    /* K-chunk loop: descriptor fill + H2D + launch repeat for each K slice.
     * D2H and scatter run once after the last K chunk. */
    {
      uint32_t k_chunk_idx;
      for (k_chunk_idx = 0; k_chunk_idx < num_k_chunks; ++k_chunk_idx) {
        uint32_t k0        = k_chunk_idx * bk_chunk;
        uint32_t actual_bk = (k0 + bk_chunk <= K) ? bk_chunk : (K - k0);

        /* -- Descriptor fill: pack A/B slice [k0..k0+actual_bk) -- */
        phase_t0 = now_ms();
        for (i = 0; i < g_nr_of_dpus; ++i) {
          uint32_t start = wave_idx * max_tasks_wave;
          uint32_t count = wave_task_counts[i];
          uint32_t t;
          uint32_t a_cur = 0;
          uint32_t b_cur = 0;
          uint32_t c_cur = 0;
          uint32_t unique_b_count = 0;
          uint32_t unique_a_count = 0;
          uint8_t* dpu_desc = desc_xfer + (size_t)i * (size_t)desc_xfer_len;
          uint8_t* dpu_A = A_xfer + (size_t)i * (size_t)a_xfer_len;
          uint8_t* dpu_B = B_xfer + (size_t)i * (size_t)b_xfer_len;

          if (reuse_policy == PIM_REUSE_POLICY_REUSE_A) {
            /* Pass 1 (REUSE_A): pack unique A tiles; B will be packed per-task in pass 2. */
            for (t = 0; t < count; ++t) {
              const host_task_info_t* task =
                  task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)t;
              int slot = find_pid_m_index(unique_pid_m, unique_a_count, task->pid_m);
              if (slot < 0) {
                uint32_t r;
                uint32_t offset = a_cur;
                slot = (int)unique_a_count;
                unique_pid_m[unique_a_count] = task->pid_m;
                unique_a_offset[unique_a_count] = offset;
                unique_a_count += 1;
                for (r = 0; r < task->rows; ++r) {
                  const T* src_row = A + (size_t)(task->pid_m * BM + r) * (size_t)K + (size_t)k0;
                  T* dst_row = (T*)(void*)(dpu_A + (size_t)offset +
                                           (size_t)r * (size_t)actual_bk * sizeof(T));
                  memcpy(dst_row, src_row, (size_t)actual_bk * sizeof(T));
                }
                a_cur += align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)actual_bk * sizeof(T)));
              }
              task_a_slot[t] = (uint32_t)slot;
            }
          } else {
            /* Pass 1 (default / REUSE_B): pack unique B tiles; A will be packed per-task in pass 2. */
            for (t = 0; t < count; ++t) {
              const host_task_info_t* task =
                  task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)t;
              int slot = find_pid_n_index(unique_pid_n, unique_b_count, task->pid_n);
              if (slot < 0) {
                uint32_t cols = task->cols;
                uint32_t offset = b_cur;
                slot = (int)unique_b_count;
                unique_pid_n[unique_b_count] = task->pid_n;
                unique_b_offset[unique_b_count] = offset;
                unique_b_count += 1;
                _pack_b_tile(dpu_B + (size_t)offset,
                             B, packed_b, task->pid_n, BN, N, K,
                             k0, actual_bk, cols, transb);
                b_cur += align8_u32((uint32_t)((uint64_t)cols * (uint64_t)actual_bk * sizeof(T)));
              }
              task_b_slot[t] = (uint32_t)slot;
            }
          }

          /* Pass 2: fill descriptors and pack the non-deduped matrix data. */
          for (t = 0; t < count; ++t) {
            const host_task_info_t* task =
                task_table + (size_t)i * (size_t)max_tasks_per_dpu + (size_t)start + (size_t)t;
            pim_task_desc_t desc;

            desc.pid_m    = task->pid_m;
            desc.pid_n    = task->pid_n;
            desc.rows     = task->rows;
            desc.cols     = task->cols;
            desc.c_offset = c_cur;
            desc.a_bytes  = align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)actual_bk * sizeof(T)));
            desc.b_bytes  = align8_u32((uint32_t)((uint64_t)task->cols * (uint64_t)actual_bk * sizeof(T)));
            desc.c_bytes  = align8_u32((uint32_t)((uint64_t)task->rows * (uint64_t)task->cols * sizeof(T2)));

            if (reuse_policy == PIM_REUSE_POLICY_REUSE_A) {
              /* A is deduped; B is unique per task. */
              desc.a_offset = unique_a_offset[task_a_slot[t]];
              desc.b_offset = b_cur;
              _pack_b_tile(dpu_B + (size_t)b_cur,
                           B, packed_b, task->pid_n, BN, N, K,
                           k0, actual_bk, task->cols, transb);
              b_cur += desc.b_bytes;
            } else {
              uint32_t r;
              /* B is deduped; A is unique per task. */
              desc.a_offset = a_cur;
              desc.b_offset = unique_b_offset[task_b_slot[t]];
              for (r = 0; r < task->rows; ++r) {
                const T* src_row = A + (size_t)(task->pid_m * BM + r) * (size_t)K + (size_t)k0;
                T* dst_row = (T*)(void*)(dpu_A + (size_t)a_cur +
                                         (size_t)r * (size_t)actual_bk * sizeof(T));
                memcpy(dst_row, src_row, (size_t)actual_bk * sizeof(T));
              }
              a_cur += desc.a_bytes;
            }

            memcpy(dpu_desc + (size_t)t * sizeof(pim_task_desc_t), &desc, sizeof(pim_task_desc_t));
            wave_desc_host[(size_t)i * (size_t)max_tasks_wave + (size_t)t] = desc;
            c_cur += desc.c_bytes;
          }

          input_args[i].nr_of_dpus      = g_nr_of_dpus;
          input_args[i].dpu_num         = i;
          input_args[i].m_size          = M;
          input_args[i].k_size          = actual_bk;
          input_args[i].n_size          = N;
          input_args[i].bm              = BM;
          input_args[i].bk              = BK;
          input_args[i].bn              = BN;
          input_args[i].transb          = transb;
          input_args[i].schedule_policy = schedule_policy;
          input_args[i].task_count      = count;
          input_args[i].desc_offset     = desc_region_offset;
          input_args[i].a_offset        = a_region_offset;
          input_args[i].b_offset        = b_region_offset;
          input_args[i].c_offset        = c_region_offset;
          input_args[i].desc_bytes      = wave_desc_bytes[i];
          input_args[i].a_bytes         = wave_a_bytes[i];
          input_args[i].b_bytes         = wave_b_bytes[i];
          input_args[i].c_bytes         = wave_c_bytes[i];
          input_args[i].accum_mode      = (k_chunk_idx > 0) ? 1u : 0u;
        }
        phase_t1 = now_ms();
        phase_pack_ms += (phase_t1 - phase_t0);

        /* Accumulate actual A+B data bytes packed this K-chunk for the autotuner. */
        {
          uint32_t pi;
          for (pi = 0; pi < g_nr_of_dpus; ++pi) {
            pack_bytes_acc += (uint64_t)wave_a_bytes[pi] + (uint64_t)wave_b_bytes[pi];
          }
        }

        /* -- H2D: args, descriptors, A slice, B slice -- */
        phase_t0 = now_ms();
        {
          uint32_t iarg = 0;
          struct dpu_set_t dpu;
          DPU_FOREACH(g_dpu_set, dpu, iarg) {
            DPU_ASSERT(dpu_prepare_xfer(dpu, input_args + iarg));
          }
          DPU_ASSERT(dpu_push_xfer(g_dpu_set, DPU_XFER_TO_DPU, "DPU_INPUT_ARGUMENTS", 0,
                                   sizeof(dpu_arguments_t), DPU_XFER_DEFAULT));
        }
        {
          uint32_t ix = 0;
          struct dpu_set_t dpu;
          DPU_FOREACH(g_dpu_set, dpu, ix) {
            DPU_ASSERT(dpu_prepare_xfer(dpu, desc_xfer + (size_t)ix * (size_t)desc_xfer_len));
          }
          DPU_ASSERT(dpu_push_xfer(g_dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                                   desc_region_offset, desc_xfer_len, DPU_XFER_DEFAULT));
        }
        {
          uint32_t ix = 0;
          struct dpu_set_t dpu;
          DPU_FOREACH(g_dpu_set, dpu, ix) {
            DPU_ASSERT(dpu_prepare_xfer(dpu, A_xfer + (size_t)ix * (size_t)a_xfer_len));
          }
          DPU_ASSERT(dpu_push_xfer(g_dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                                   a_region_offset, a_xfer_len, DPU_XFER_DEFAULT));
        }
        {
          uint32_t ix = 0;
          struct dpu_set_t dpu;
          DPU_FOREACH(g_dpu_set, dpu, ix) {
            DPU_ASSERT(dpu_prepare_xfer(dpu, B_xfer + (size_t)ix * (size_t)b_xfer_len));
          }
          DPU_ASSERT(dpu_push_xfer(g_dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                                   b_region_offset, b_xfer_len, DPU_XFER_DEFAULT));
        }
        phase_t1 = now_ms();
        phase_to_ms += (phase_t1 - phase_t0);

        /* -- Launch DPU -- */
        phase_t0 = now_ms();
        DPU_ASSERT(dpu_launch(g_dpu_set, DPU_SYNCHRONOUS));
        phase_t1 = now_ms();
        phase_compute_ms += (phase_t1 - phase_t0);

        {
          uint64_t to_bytes = (uint64_t)g_nr_of_dpus *
                              ((uint64_t)sizeof(dpu_arguments_t) + (uint64_t)desc_xfer_len +
                               (uint64_t)a_xfer_len + (uint64_t)b_xfer_len);
          total_to_bytes_acc += to_bytes;
          launches_acc += 1;
        }
      } /* end k_chunk_idx loop */
    } /* end K-chunk block */

    /* -- D2H: collect C (once per wave, after all K chunks) -- */
    phase_t0 = now_ms();
    {
      uint32_t ix = 0;
      struct dpu_set_t dpu;
      DPU_FOREACH(g_dpu_set, dpu, ix) {
        DPU_ASSERT(dpu_prepare_xfer(dpu, C_recv + (size_t)ix * (size_t)c_xfer_len));
      }
      DPU_ASSERT(dpu_push_xfer(g_dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                               c_region_offset, c_xfer_len, DPU_XFER_DEFAULT));
    }
    phase_t1 = now_ms();
    phase_from_ms += (phase_t1 - phase_t0);

    /* -- Scatter: write C tiles back to host output array -- */
    phase_t0 = now_ms();
    for (i = 0; i < g_nr_of_dpus; ++i) {
      uint32_t count = wave_task_counts[i];
      uint32_t t;
      const uint8_t* dpu_C = C_recv + (size_t)i * (size_t)c_xfer_len;
      for (t = 0; t < count; ++t) {
        const pim_task_desc_t* desc =
            wave_desc_host + (size_t)i * (size_t)max_tasks_wave + (size_t)t;
        const T2* src_tile = (const T2*)(const void*)(dpu_C + (size_t)desc->c_offset);
        uint32_t rr;
        for (rr = 0; rr < desc->rows; ++rr) {
          T2* dst_row = C + (size_t)(desc->pid_m * BM + rr) * (size_t)N +
                        (size_t)desc->pid_n * (size_t)BN;
          const T2* src_row = src_tile + (size_t)rr * (size_t)desc->cols;
          memcpy(dst_row, src_row, (size_t)desc->cols * sizeof(T2));
        }
      }
    }
    phase_t1 = now_ms();
    phase_scatter_ms += (phase_t1 - phase_t0);

    {
      uint64_t from_bytes = (uint64_t)g_nr_of_dpus * (uint64_t)c_xfer_len;
      total_from_bytes_acc += from_bytes;
    }

    free(desc_xfer);
    free(A_xfer);
    free(B_xfer);
    free(C_recv);
  }

  call_elapsed_ms = now_ms() - call_start_ms;

  _log_stats_add(total_to_bytes_acc, total_from_bytes_acc, launches_acc);
  _log_stats_print("global_tile_static",
                   total_to_bytes_acc,
                   total_from_bytes_acc,
                   launches_acc,
                   active_dpus,
                   BM,
                   BN,
                   BK,
                   wave_count);
  _log_stats_print_summary_call(total_to_bytes_acc,
                                total_from_bytes_acc,
                                launches_acc,
                                active_dpus,
                                max_tasks_per_dpu,
                                BM,
                                BN,
                                BK,
                                wave_count,
                                call_elapsed_ms,
                                phase_pack_ms,
                                phase_to_ms,
                                phase_launch_ms,
                                phase_from_ms,
                                phase_scatter_ms,
                                phase_compute_ms);

  free(dpu_task_counts);
  free(dpu_task_cursor);
  free(task_table);
  free(input_args);
  free(wave_task_counts);
  free(wave_desc_bytes);
  free(wave_a_bytes);
  free(wave_b_bytes);
  free(wave_c_bytes);
  free(wave_desc_host);
  FREE_WAVE_SCRATCH();
#undef FREE_WAVE_SCRATCH

  if (out_stats) {
    out_stats->pack_ms      = phase_pack_ms;
    out_stats->h2d_ms       = phase_to_ms;
    out_stats->compute_ms   = phase_compute_ms;
    out_stats->d2h_ms       = phase_from_ms;
    out_stats->scatter_ms   = phase_scatter_ms;
    out_stats->total_ms     = call_elapsed_ms;
    out_stats->active_dpus  = active_dpus;
    out_stats->tasks_per_dpu = max_tasks_per_dpu;
    out_stats->waves        = wave_count;
  }

  return 0;
}
