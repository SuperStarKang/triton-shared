#ifndef TRITON_PIM_LAUNCH_H_
#define TRITON_PIM_LAUNCH_H_

#include <stdint.h>
#include "../support/common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Per-call execution statistics.
// ---------------------------------------------------------------------------
typedef struct {
  double   pack_ms;
  double   h2d_ms;
  double   compute_ms;
  double   d2h_ms;
  double   scatter_ms;
  double   total_ms;
  uint32_t active_dpus;
  uint32_t tasks_per_dpu;
  uint32_t waves;
} pim_call_stats_t;

// ---------------------------------------------------------------------------
// pim_runtime_plan_t — two-level execution plan for triton_pim_kernel_launch.
//
// Mirrors triton-shared/include/triton-shared/runtime/pim_runtime_plan.h.
// Keep the two definitions in sync when adding fields.
// ---------------------------------------------------------------------------

// Common plan: hardware-agnostic optimization intent.
typedef struct {
  int64_t tile_m;           // output tile rows (BM)
  int64_t tile_n;           // output tile columns (BN)
  int64_t tile_k;           // contraction tile depth (BK)
  int32_t split_preference; // 0=unknown 1=M 2=N 3=K
  int32_t reuse_preference; // 0=none 1=LHS 2=RHS
  int32_t reduction_hint;   // 0=none 1=partial 2=inplace
  int32_t layout_requirement; // 0=row-major 1=col-major
  int32_t prepack_allowed;
  int32_t execution_goal;   // 0=throughput 1=latency 2=memory_saving
} pim_common_plan_t;

// UPMEM vendor plan: concrete UPMEM-specific execution parameters.
// Reuse policy values — must match PIMDialect.td ReusePolicy I32EnumAttr
// and triton-shared/runtime/pim_runtime_plan.h PimUpmemReusePolicy.
#define PIM_REUSE_POLICY_UNKNOWN  0
#define PIM_REUSE_POLICY_STREAM_A 1
#define PIM_REUSE_POLICY_STREAM_B 2
#define PIM_REUSE_POLICY_REUSE_A  3  // A stationary: same pid_m tiles co-located
#define PIM_REUSE_POLICY_REUSE_B  4  // B stationary: same pid_n tiles co-located

typedef struct {
  uint32_t active_dpus;    // DPUs to activate for this launch
  uint32_t tasklets;       // tasklets per DPU (NR_TASKLETS, compile-time)
  int32_t  wave_policy;    // 0 = GLOBAL_TILE_STATIC (only supported policy)
  int32_t  reuse_policy;   // PIM_REUSE_POLICY_* above
  int32_t  reuse_degrade;  // 0=full 1=partial 2=failed
  int32_t  pack_format;    // 0=none 1=int8 2=int4
  uint32_t bk_chunk;       // K-loop chunk size in elements (0 = default)
  uint32_t alignment;      // DMA alignment in bytes (0 = default = 8)
  int32_t  memory_fit_mode;
} pim_upmem_plan_t;

#define PIM_VENDOR_UPMEM 1u

// Combined plan passed to triton_pim_kernel_launch.
typedef struct {
  uint32_t          vendor_id;  // PIM_VENDOR_UPMEM
  pim_common_plan_t common;
  pim_upmem_plan_t  upmem;
} pim_runtime_plan_t;

// ---------------------------------------------------------------------------
// Prepacked tensor: B pre-transposed from row-major [K×N] to col-major [N×K].
//
// Usage:
//   pim_packed_tensor_t pb;
//   pim_prepack_b(B, N, K, &pb);          // one-time cost
//   pim_register_packed_b(B, &pb);        // register for automatic use
//   // ... repeated triton_pim_kernel_launch calls use pb automatically ...
//   pim_unregister_packed_b(B);
//   pim_free_packed_tensor(&pb);
// ---------------------------------------------------------------------------
typedef struct {
  void*    data;        // col-major buffer: data[n*K + k] = B_orig[k*N + n]
  uint32_t N;
  uint32_t K;
} pim_packed_tensor_t;

// Pack B from row-major [K×N] into col-major [N×K].
// Caller owns the result; release with pim_free_packed_tensor().
int  pim_prepack_b(const T* B, uint32_t N, uint32_t K, pim_packed_tensor_t* out);
void pim_free_packed_tensor(pim_packed_tensor_t* packed);

// Register/unregister a packed tensor keyed by the original B pointer.
// Once registered, triton_pim_kernel_launch uses the packed form automatically.
void pim_register_packed_b(const T* orig, const pim_packed_tensor_t* packed);
void pim_unregister_packed_b(const T* orig);

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------
int triton_pim_init(const char* dpu_binary_path, uint32_t nr_of_dpus);
void triton_pim_finalize(void);

// Struct-based entry point.
// plan->common.tile_{m,k,n} supply BM/BK/BN.
// plan->upmem.active_dpus supplies the DPU count used for the launch.
// out_stats may be NULL to skip collection.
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
    pim_call_stats_t* out_stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRITON_PIM_LAUNCH_H_
