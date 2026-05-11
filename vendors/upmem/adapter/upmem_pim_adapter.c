#include "pim_adapter_abi.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PIM_VENDOR_UPMEM 1u
#define PIM_BINARY_ID "upmem_gemm_int8_i32"
#define PIM_DEFAULT_MAX_DPUS 2048u
#define PIM_DEFAULT_TASKLETS 16u
#define PIM_DEFAULT_ALIGNMENT 8u

typedef struct {
  int64_t tile_m;
  int64_t tile_n;
  int64_t tile_k;
  int32_t split_preference;
  int32_t reuse_preference;
  int32_t reduction_hint;
  int32_t layout_requirement;
  int32_t prepack_allowed;
  int32_t execution_goal;
} legacy_pim_common_plan_t;

typedef struct {
  uint32_t active_dpus;
  uint32_t tasklets;
  int32_t wave_policy;
  int32_t reuse_policy;
  int32_t reuse_degrade;
  int32_t pack_format;
  uint32_t bk_chunk;
  uint32_t alignment;
  int32_t memory_fit_mode;
} legacy_pim_upmem_plan_t;

typedef struct {
  uint32_t vendor_id;
  legacy_pim_common_plan_t common;
  legacy_pim_upmem_plan_t upmem;
} legacy_pim_runtime_plan_t;

typedef struct {
  double pack_ms;
  double h2d_ms;
  double compute_ms;
  double d2h_ms;
  double scatter_ms;
  double total_ms;
  uint32_t active_dpus;
  uint32_t tasks_per_dpu;
  uint32_t waves;
} legacy_pim_call_stats_t;

typedef int (*triton_pim_init_fn_t)(const char*, uint32_t);
typedef void (*triton_pim_finalize_fn_t)(void);
typedef int (*triton_pim_kernel_launch_fn_t)(
    void*,
    void*,
    void*,
    uint32_t,
    uint32_t,
    uint32_t,
    uint32_t,
    uint32_t,
    const char*,
    const legacy_pim_runtime_plan_t*,
    legacy_pim_call_stats_t*);

static void* g_pgemm_handle = NULL;
static triton_pim_init_fn_t g_pim_init = NULL;
static triton_pim_finalize_fn_t g_pim_finalize = NULL;
static triton_pim_kernel_launch_fn_t g_pim_launch = NULL;
static char g_vendor_root[512];
static char g_pgemm_lib_path[1024];
static char g_dpu_binary_path[1024];
static uint32_t g_initialized_dpus = 0;

static void set_string(char* dst, size_t dst_size, const char* src) {
  if (!dst || dst_size == 0) return;
  if (!src) src = "";
  snprintf(dst, dst_size, "%s", src);
}

static uint32_t env_u32(const char* name, uint32_t default_value) {
  const char* raw = getenv(name);
  char* end = NULL;
  unsigned long value;
  if (!raw || raw[0] == '\0') return default_value;
  value = strtoul(raw, &end, 10);
  if (end == raw || value == 0ul || value > 0xfffffffful) return default_value;
  return (uint32_t)value;
}

static int path_exists(const char* path) {
  return path && path[0] && access(path, R_OK) == 0;
}

static void resolve_paths(const char* vendor_root) {
  const char* env_lib = getenv("TRITON_PIM_LIB");
  const char* env_binary = getenv("TRITON_PIM_DPU_BINARY");
  const char* root = vendor_root && vendor_root[0] ? vendor_root : ".";
  const char* default_root = "/home/dlrkdals/Triton/triton_shared/vendors/upmem";
  set_string(g_vendor_root, sizeof(g_vendor_root), root);
  if (env_lib && env_lib[0]) {
    set_string(g_pgemm_lib_path, sizeof(g_pgemm_lib_path), env_lib);
    if (!path_exists(g_pgemm_lib_path)) {
      snprintf(g_pgemm_lib_path, sizeof(g_pgemm_lib_path), "%s/pgemm/lib/libPGEMM.so", root);
    }
    if (!path_exists(g_pgemm_lib_path)) {
      snprintf(g_pgemm_lib_path, sizeof(g_pgemm_lib_path), "%s/pgemm/lib/libPGEMM.so", default_root);
    }
  } else {
    snprintf(g_pgemm_lib_path, sizeof(g_pgemm_lib_path), "%s/pgemm/lib/libPGEMM.so", root);
    if (!path_exists(g_pgemm_lib_path)) {
      snprintf(g_pgemm_lib_path, sizeof(g_pgemm_lib_path), "%s/pgemm/lib/libPGEMM.so", default_root);
    }
  }
  if (env_binary && env_binary[0]) {
    set_string(g_dpu_binary_path, sizeof(g_dpu_binary_path), env_binary);
    if (!path_exists(g_dpu_binary_path)) {
      snprintf(g_dpu_binary_path, sizeof(g_dpu_binary_path), "%s/pgemm/dpu/gemm_dpu_triton", root);
    }
    if (!path_exists(g_dpu_binary_path)) {
      snprintf(g_dpu_binary_path, sizeof(g_dpu_binary_path), "%s/pgemm/dpu/gemm_dpu_triton", default_root);
    }
  } else {
    snprintf(g_dpu_binary_path, sizeof(g_dpu_binary_path), "%s/pgemm/dpu/gemm_dpu_triton", root);
    if (!path_exists(g_dpu_binary_path)) {
      snprintf(g_dpu_binary_path, sizeof(g_dpu_binary_path), "%s/pgemm/dpu/gemm_dpu_triton", default_root);
    }
  }
}

static int load_pgemm(void) {
  if (g_pgemm_handle && g_pim_init && g_pim_finalize && g_pim_launch) return 0;
  g_pgemm_handle = dlopen(g_pgemm_lib_path, RTLD_LAZY | RTLD_GLOBAL);
  if (!g_pgemm_handle) {
    fprintf(stderr, "failed to load PGEMM library: %s\n", dlerror());
    return -1;
  }
  g_pim_init = (triton_pim_init_fn_t)dlsym(g_pgemm_handle, "triton_pim_init");
  g_pim_finalize = (triton_pim_finalize_fn_t)dlsym(g_pgemm_handle, "triton_pim_finalize");
  g_pim_launch = (triton_pim_kernel_launch_fn_t)dlsym(g_pgemm_handle, "triton_pim_kernel_launch");
  if (!g_pim_init || !g_pim_finalize || !g_pim_launch) {
    fprintf(stderr, "failed to resolve PGEMM symbols\n");
    return -2;
  }
  return 0;
}

int pim_adapter_init(const char* vendor_root) {
  uint32_t ndpu = env_u32("TRITON_PIM_NDPU", PIM_DEFAULT_MAX_DPUS);
  int rc;
  resolve_paths(vendor_root);
  rc = load_pgemm();
  if (rc != 0) return rc;
  rc = g_pim_init(g_dpu_binary_path, ndpu);
  if (rc != 0) return rc;
  g_initialized_dpus = ndpu;
  return 0;
}

int pim_adapter_query_capability(pim_capability_t* out) {
  if (!out) return -1;
  memset(out, 0, sizeof(*out));
  out->vendor_id = PIM_VENDOR_UPMEM;
  set_string(out->vendor_name, sizeof(out->vendor_name), "UPMEM");
  out->max_workers = env_u32("TRITON_PIM_NDPU", g_initialized_dpus ? g_initialized_dpus : PIM_DEFAULT_MAX_DPUS);
  out->max_tasklets_per_worker = 24u;
  out->worker_local_memory_bytes = 64u * 1024u;
  out->worker_private_memory_bytes = 64ull * 1024ull * 1024ull;
  out->alignment_bytes = PIM_DEFAULT_ALIGNMENT;
  return 0;
}

int pim_adapter_query_binaries(
    pim_binary_info_t* out,
    uint32_t max_count,
    uint32_t* actual_count) {
  if (actual_count) *actual_count = 1u;
  if (!out || max_count == 0) return 0;
  memset(&out[0], 0, sizeof(out[0]));
  set_string(out[0].binary_id, sizeof(out[0].binary_id), PIM_BINARY_ID);
  set_string(out[0].op, sizeof(out[0].op), "matmul");
  set_string(out[0].binary_path, sizeof(out[0].binary_path), g_dpu_binary_path);
  out[0].input_dtype = PIM_DTYPE_INT8;
  out[0].weight_dtype = PIM_DTYPE_INT8;
  out[0].output_dtype = PIM_DTYPE_INT32;
  out[0].input_layouts = PIM_LAYOUT_ROW_MAJOR;
  out[0].weight_layouts = PIM_LAYOUT_ROW_MAJOR;
  out[0].output_layouts = PIM_LAYOUT_ROW_MAJOR;
  return 0;
}

int pim_adapter_query_constraints(
    const char* binary_id,
    pim_binary_constraints_t* out) {
  if (!binary_id || strcmp(binary_id, PIM_BINARY_ID) != 0 || !out) return -1;
  memset(out, 0, sizeof(*out));
  out->min_tile_m = 32;
  out->max_tile_m = 256;
  out->min_tile_n = 16;
  out->max_tile_n = 64;
  out->min_tile_k = 64;
  out->max_tile_k = 256;
  out->tile_m_power_of_two = 1u;
  out->tile_n_power_of_two = 1u;
  out->tile_k_power_of_two = 1u;
  out->min_worker_count = 1u;
  out->max_worker_count = env_u32("TRITON_PIM_NDPU", PIM_DEFAULT_MAX_DPUS);
  out->supported_tasklets_mask = (1u << 16);
  out->requires_aligned_buffers = 1u;
  out->alignment_bytes = PIM_DEFAULT_ALIGNMENT;
  return 0;
}

int pim_adapter_launch_matmul(
    void* a,
    void* b,
    void* c,
    const pim_launch_plan_t* plan,
    pim_call_stats_t* out_stats) {
  legacy_pim_runtime_plan_t legacy_plan;
  legacy_pim_call_stats_t legacy_stats;
  uint32_t grid_m;
  uint32_t grid_n;
  int rc;
  if (!a || !b || !c || !plan) return -1;
  if (strcmp(plan->binary_id, PIM_BINARY_ID) != 0) return -2;
  if (!g_pim_launch) {
    rc = load_pgemm();
    if (rc != 0) return rc;
  }

  memset(&legacy_plan, 0, sizeof(legacy_plan));
  memset(&legacy_stats, 0, sizeof(legacy_stats));
  legacy_plan.vendor_id = PIM_VENDOR_UPMEM;
  legacy_plan.common.tile_m = plan->tile_m;
  legacy_plan.common.tile_n = plan->tile_n;
  legacy_plan.common.tile_k = plan->tile_k;
  legacy_plan.upmem.active_dpus = plan->worker_count;
  legacy_plan.upmem.tasklets = plan->tasklets_per_worker ? plan->tasklets_per_worker : PIM_DEFAULT_TASKLETS;
  legacy_plan.upmem.wave_policy = 0;
  legacy_plan.upmem.reuse_policy = 0;
  legacy_plan.upmem.pack_format = 0;
  legacy_plan.upmem.alignment = PIM_DEFAULT_ALIGNMENT;
  legacy_plan.upmem.bk_chunk = 0;

  grid_m = (uint32_t)((plan->m + plan->tile_m - 1) / plan->tile_m);
  grid_n = (uint32_t)((plan->n + plan->tile_n - 1) / plan->tile_n);
  rc = g_pim_launch(
      a,
      b,
      c,
      (uint32_t)plan->m,
      (uint32_t)plan->k,
      (uint32_t)plan->n,
      grid_m,
      grid_n,
      g_dpu_binary_path,
      &legacy_plan,
      &legacy_stats);
  if (rc != 0) return rc;

  if (out_stats) {
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->total_ms = legacy_stats.total_ms;
    out_stats->pack_ms = legacy_stats.pack_ms;
    out_stats->h2d_ms = legacy_stats.h2d_ms;
    out_stats->compute_ms = legacy_stats.compute_ms;
    out_stats->d2h_ms = legacy_stats.d2h_ms;
    out_stats->scatter_ms = legacy_stats.scatter_ms;
    out_stats->worker_count = legacy_stats.active_dpus;
    out_stats->waves = legacy_stats.waves;
  }
  return 0;
}

void pim_adapter_finalize(void) {
  if (g_pim_finalize) g_pim_finalize();
  if (g_pgemm_handle) {
    dlclose(g_pgemm_handle);
    g_pgemm_handle = NULL;
  }
  g_pim_init = NULL;
  g_pim_finalize = NULL;
  g_pim_launch = NULL;
  g_initialized_dpus = 0;
}
