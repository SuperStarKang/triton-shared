// pim_capability.h — Hardware capability query interface for PIM backends.
//
// Provides structured information about a PIM device so that vendor
// materialisation passes, the autotuner, and future LLM agents can make
// informed optimisation decisions without hard-coding hardware constants.
//
// Usage:
//   pim_capability_t cap;
//   if (pim_query_capability(PIM_VENDOR_UPMEM, &cap) == 0) {
//       // use cap.per_worker_memory_bytes to check WRAM fit, etc.
//   }

#ifndef TRITON_SHARED_RUNTIME_PIM_CAPABILITY_H
#define TRITON_SHARED_RUNTIME_PIM_CAPABILITY_H

#include <stdint.h>
#include "pim_runtime_plan.h"  // for PIM_VENDOR_* constants

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// pim_capability_t
//
// Memory hierarchy:
//   total_device_memory_bytes  — aggregate across all workers
//                                (UPMEM: MRAM × DPU count)
//   per_worker_memory_bytes    — per-worker addressable memory
//                                (UPMEM: MRAM 64 MB per DPU)
//                                This is the *primary* constraint for planner
//                                decisions (tile sizing, split-K threshold).
//   per_worker_local_bytes     — fast local scratchpad per worker
//                                (UPMEM: WRAM 64 KB per DPU)
//                                Determines micro-kernel buffer sizes (BK cap).
// ---------------------------------------------------------------------------

typedef struct {
    // Vendor identification.
    uint32_t vendor_id;          // PIM_VENDOR_UPMEM (see pim_runtime_plan.h)
    char     vendor_name[32];    // human-readable name

    // Worker count.
    uint32_t worker_count;           // total available workers (UPMEM: DPU count)
    uint32_t worker_parallelism;     // fine-grained parallelism per worker
                                     // (UPMEM: NR_TASKLETS, compile-time const)

    // Memory hierarchy  (three distinct levels).
    uint64_t total_device_memory_bytes;  // aggregate (UPMEM: MRAM × workers)
    uint64_t per_worker_memory_bytes;    // per-worker capacity (UPMEM: MRAM)
    uint64_t per_worker_local_bytes;     // fast scratchpad (UPMEM: WRAM)

    // Bandwidth (host ↔ device, GB/s, aggregate across all workers).
    double   bandwidth_gbps;

    // Feature flags.
    uint8_t  supports_prepack;          // runtime can accept pre-packed tensors
    uint8_t  supported_pack_formats;    // bitmask of PimUpmemPackFormat values
} pim_capability_t;

// ---------------------------------------------------------------------------
// pim_query_capability()
//
// Fills *out with the capability descriptor for the given vendor.
// Returns 0 on success, -1 if vendor_id is not supported or the device is
// not present.
//
// The returned struct is value-typed (no heap allocation); the caller owns it.
// ---------------------------------------------------------------------------
int pim_query_capability(uint32_t vendor_id, pim_capability_t* out);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // TRITON_SHARED_RUNTIME_PIM_CAPABILITY_H
