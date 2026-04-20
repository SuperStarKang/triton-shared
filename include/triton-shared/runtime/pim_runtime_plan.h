// pim_runtime_plan.h — Two-level execution plan for PIM matmul dispatch.
//
// Common Plan:  hardware-agnostic optimization intent (tiling, reuse preference,
//               reduction strategy, execution goal).  Produced by common PIM
//               passes; consumed by vendor materialisation passes.
//
// UPMEM Vendor Plan: UPMEM-specific concretisation of the Common Plan.
//               Produced by upmem-plan-materialize; consumed by
//               pim-to-runtime-calls and triton_pim_kernel_launch().
//
// Future vendors add their own vendor plan struct and leave the common plan
// unchanged.

#ifndef TRITON_SHARED_RUNTIME_PIM_RUNTIME_PLAN_H
#define TRITON_SHARED_RUNTIME_PIM_RUNTIME_PLAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Common Plan enums  (hardware-agnostic)
// ---------------------------------------------------------------------------

// Preferred dimension to split work across parallel workers.
// Vendor materialisation maps this to a hardware-specific assignment.
typedef enum {
    PIM_SPLIT_PREF_UNKNOWN = 0,
    PIM_SPLIT_PREF_M       = 1,  // split along output rows
    PIM_SPLIT_PREF_N       = 2,  // split along output columns
    PIM_SPLIT_PREF_K       = 3,  // split along the contraction axis (needs reduction)
} PimSplitPreference;

// Preferred operand to reuse across tiles (i.e. the "stationary" operand).
// Concrete reuse mechanism (dedup, wave co-location, …) is vendor-specific.
typedef enum {
    PIM_REUSE_PREF_NONE    = 0,
    PIM_REUSE_PREF_LHS     = 1,  // prefer reusing A
    PIM_REUSE_PREF_RHS     = 2,  // prefer reusing B
} PimReusePreference;

// High-level objective used to bias vendor-side heuristics (e.g. active_dpus).
typedef enum {
    PIM_GOAL_THROUGHPUT    = 0,  // maximise compute throughput (default)
    PIM_GOAL_LATENCY       = 1,  // minimise end-to-end latency
    PIM_GOAL_MEMORY_SAVING = 2,  // minimise memory traffic / footprint
} PimExecutionGoal;

// Abstract reduction strategy (concrete implementation is vendor-specific).
typedef enum {
    PIM_REDUCTION_NONE     = 0,  // no reduction needed (full K per worker)
    PIM_REDUCTION_PARTIAL  = 1,  // workers compute partial sums; host reduces
    PIM_REDUCTION_INPLACE  = 2,  // workers reduce in-place (atomic or DPU-side)
} PimReductionHint;

// ---------------------------------------------------------------------------
// Common Plan
//
// All fields reflect *optimization intent*, not hardware resource counts.
// Vendor materialisation passes translate these into hardware-specific values.
// ---------------------------------------------------------------------------
typedef struct {
    // Tile sizes (elements, not bytes).  0 = "let vendor decide".
    int64_t tile_m;
    int64_t tile_n;
    int64_t tile_k;

    // Split / reuse / reduction preferences.
    PimSplitPreference   split_preference;
    PimReusePreference   reuse_preference;
    PimReductionHint     reduction_hint;

    // Layout requirement for all operands.
    // 0 = row-major (default), 1 = col-major.
    uint8_t layout_requirement;

    // Whether the caller allows the runtime to pre-pack an operand for later
    // reuse (e.g. pack B into a vendor-optimal format before the first call).
    uint8_t prepack_allowed;

    // High-level objective that biases vendor heuristics (e.g. active_dpus).
    PimExecutionGoal execution_goal;
} pim_common_plan_t;

// ---------------------------------------------------------------------------
// UPMEM Vendor Plan
//
// Concrete execution parameters for UPMEM DPU hardware.
// Produced by upmem-plan-materialize from a pim_common_plan_t.
// ---------------------------------------------------------------------------

// UPMEM-specific reuse policy (concrete counterpart of PimReusePreference).
typedef enum {
    PIM_UPMEM_REUSE_NONE   = 0,
    PIM_UPMEM_REUSE_A      = 1,  // A is the stationary operand; B streams
    PIM_UPMEM_REUSE_B      = 2,  // B is the stationary operand; A streams
    PIM_UPMEM_STREAM_A     = 3,  // A fully streamed (no reuse)
    PIM_UPMEM_STREAM_B     = 4,  // B fully streamed (no reuse)
} PimUpmemReusePolicy;

// Degree to which the reuse_preference was successfully concretised.
// Recorded by upmem-plan-materialize; consumed by autotune/agent.
typedef enum {
    PIM_REUSE_DEGRADE_NONE    = 0,  // fully concretised as requested
    PIM_REUSE_DEGRADE_PARTIAL = 1,  // partially achieved (e.g. WRAM too small)
    PIM_REUSE_DEGRADE_FAILED  = 2,  // could not be achieved; fell back to STREAM
} PimReuseDegradeLevel;

// B-operand (rhs) packing format used for DPU transfer optimisation.
typedef enum {
    PIM_UPMEM_PACK_NONE  = 0,
    PIM_UPMEM_PACK_INT8  = 1,
    PIM_UPMEM_PACK_INT4  = 2,
} PimUpmemPackFormat;

typedef struct {
    // Hardware resource allocation.
    uint32_t active_dpus;   // number of DPUs to use (0 = use all available)
    uint32_t tasklets;      // tasklets per DPU (NR_TASKLETS, compile-time constant)

    // Scheduler.
    uint8_t  wave_policy;   // 0 = GLOBAL_TILE_STATIC (only policy currently)

    // Reuse concretisation (derived from common.reuse_preference).
    PimUpmemReusePolicy   reuse_policy;
    PimReuseDegradeLevel  reuse_degrade;  // quality of the concretisation

    // Data format.
    PimUpmemPackFormat    pack_format;

    // K-loop chunk size sent to the DPU kernel (bk_chunk elements, not bytes).
    // 0 = let the DPU kernel use the default (k_size, capped at WRAM budget).
    uint32_t bk_chunk;

    // DMA transfer alignment in bytes (minimum 8 for UPMEM).
    uint32_t alignment;

    // Memory fit strategy (0 = default: always-fit; 1 = split-if-overflow).
    uint8_t  memory_fit_mode;
} pim_upmem_plan_t;

// ---------------------------------------------------------------------------
// Combined runtime plan  (passed to triton_pim_kernel_launch)
//
// The vendor_id field selects which vendor_plan union member is valid.
// Future vendors add a new struct to the union.
//
// Long-term, this can become a tagged union:
//   uint32_t vendor_id;
//   union { pim_upmem_plan_t upmem; /* pim_vendor_b_plan_t vb; */ } vendor;
// For now the upmem field is used directly (single active vendor).
// ---------------------------------------------------------------------------

#define PIM_VENDOR_UPMEM  1u

typedef struct {
    uint32_t          vendor_id;   // PIM_VENDOR_UPMEM (or future vendor)
    pim_common_plan_t common;
    pim_upmem_plan_t  upmem;      // valid when vendor_id == PIM_VENDOR_UPMEM
} pim_runtime_plan_t;

#ifdef __cplusplus
} // extern "C"
#endif

#endif // TRITON_SHARED_RUNTIME_PIM_RUNTIME_PLAN_H
