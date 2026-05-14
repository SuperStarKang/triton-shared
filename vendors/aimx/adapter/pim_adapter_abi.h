#ifndef TRITON_SHARED_PIM_ADAPTER_ABI_H_
#define TRITON_SHARED_PIM_ADAPTER_ABI_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  PIM_DTYPE_INVALID = 0,
  PIM_DTYPE_INT8    = 1,
  PIM_DTYPE_INT16   = 2,
  PIM_DTYPE_INT32   = 3,
  PIM_DTYPE_FP16    = 4,
  PIM_DTYPE_FP32    = 5,
  /* BF16 (bfloat16) is stored as uint16_t and handled natively by AiMX.
   * FP16 (IEEE 754 half) is a different format — do not conflate the two. */
  PIM_DTYPE_BF16    = 6
} pim_dtype_t;

typedef enum {
  PIM_LAYOUT_ROW_MAJOR     = 1u << 0,
  PIM_LAYOUT_COL_MAJOR     = 1u << 1,
  PIM_LAYOUT_VENDOR_PACKED = 1u << 2
} pim_layout_mask_t;

typedef struct {
  uint32_t vendor_id;
  char vendor_name[64];
  uint32_t max_workers;
  uint32_t max_tasklets_per_worker;
  uint64_t worker_local_memory_bytes;
  uint64_t worker_private_memory_bytes;
  uint32_t alignment_bytes;
} pim_capability_t;

typedef struct {
  char binary_id[128];
  char op[32];
  char binary_path[256];
  uint32_t input_dtype;
  uint32_t weight_dtype;
  uint32_t output_dtype;
  uint32_t input_layouts;
  uint32_t weight_layouts;
  uint32_t output_layouts;
} pim_binary_info_t;

typedef struct {
  int64_t min_tile_m;
  int64_t max_tile_m;
  int64_t min_tile_n;
  int64_t max_tile_n;
  int64_t min_tile_k;
  int64_t max_tile_k;
  uint32_t tile_m_power_of_two;
  uint32_t tile_n_power_of_two;
  uint32_t tile_k_power_of_two;
  uint32_t min_worker_count;
  uint32_t max_worker_count;
  uint32_t supported_tasklets_mask;
  uint32_t requires_aligned_buffers;
  uint32_t alignment_bytes;
} pim_binary_constraints_t;

typedef struct {
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t tile_m;
  int64_t tile_n;
  int64_t tile_k;
  uint32_t worker_count;
  uint32_t tasklets_per_worker;
  uint32_t input_dtype;
  uint32_t weight_dtype;
  uint32_t output_dtype;
  uint32_t input_layout;
  uint32_t weight_layout;
  uint32_t output_layout;
  char binary_id[128];
} pim_launch_plan_t;

typedef struct {
  double total_ms;
  double pack_ms;
  double h2d_ms;
  double compute_ms;
  double d2h_ms;
  double scatter_ms;
  uint64_t h2d_bytes;
  uint64_t d2h_bytes;
  uint32_t worker_count;
  uint32_t waves;
} pim_call_stats_t;

int pim_adapter_init(const char* vendor_root);
int pim_adapter_query_capability(pim_capability_t* out);
int pim_adapter_query_binaries(
    pim_binary_info_t* out,
    uint32_t max_count,
    uint32_t* actual_count);
int pim_adapter_query_constraints(
    const char* binary_id,
    pim_binary_constraints_t* out);
int pim_adapter_launch_matmul(
    void* a,
    void* b,
    void* c,
    const pim_launch_plan_t* plan,
    pim_call_stats_t* out_stats);
void pim_adapter_finalize(void);

#ifdef __cplusplus
}
#endif

#endif /* TRITON_SHARED_PIM_ADAPTER_ABI_H_ */
