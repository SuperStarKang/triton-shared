#ifndef _COMMON_H_
#define _COMMON_H_
#include <stdint.h>
// #include <half.h>

#define MIN(a, b) (((a) < (b)) ? (a) : (b))

#define EVAL 1

#define opThread 8

// Transfer size between MRAM and WRAM
#ifdef BL
#define BLOCK_SIZE_LOG2 BL
#define BLOCK_SIZE (1 << BLOCK_SIZE_LOG2)
#else
#define BLOCK_SIZE_LOG2 8
#define BLOCK_SIZE (1 << BLOCK_SIZE_LOG2)
#define BL BLOCK_SIZE_LOG2
#endif

// 1 : int8 2: int32 3: float  ! NO 

#ifdef PREC
#define PRECISION PREC
#else
#define PRECISION 4
#endif

// #define PRECISION 3

// Data type
#if PRECISION == 1
#define T int8_t
#define T2 int32_t
#elif PRECISION == 2
#define T uint32_t
#define T2 uint64_t
#elif PRECISION == 3
#define T float
#define T2 float
#else
#define T int8_t
#define T2 int32_t
// #define T double
#endif

#ifndef ENERGY
#define ENERGY 0
#endif
#define PRINT 1
#ifndef is_simulator
#define is_simulator 0
#endif
#ifndef DEBUG
#define DEBUG 0
#endif
#ifndef PROFILE
#define PROFILE 1
#endif

// #define debug_kernel 0
#ifndef debug_kernel
#define debug_kernel 0
#endif
#define DO_GEMM_HOST 0

// Scheduling policy values shared by host/runtime and DPU kernel.
#define PIM_SCHED_GLOBAL_TILE_STATIC 1u

// Per-tile descriptor used by the DPU persistent worker.
typedef struct {
    uint32_t pid_m;
    uint32_t pid_n;
    uint32_t rows;
    uint32_t cols;
    uint32_t a_offset;   // byte offset in A_pack region
    uint32_t b_offset;   // byte offset in B_pack region
    uint32_t c_offset;   // byte offset in C_pack region
    uint32_t a_bytes;    // aligned byte size of this tile's A payload
    uint32_t b_bytes;    // aligned byte size of this tile's B payload
    uint32_t c_bytes;    // aligned byte size of this tile's C payload
} pim_task_desc_t;

// Structures used by both the host and the dpu to communicate information.
typedef struct {
    uint32_t nr_of_dpus;       // if dpu_num >= nr_of_dpus, return in kernel
    uint32_t dpu_num;
    uint32_t m_size;           // M
    uint32_t k_size;           // K
    uint32_t n_size;           // N
    uint32_t bm;
    uint32_t bk;
    uint32_t bn;
    uint32_t transb;
    uint32_t schedule_policy;
    uint32_t task_count;
    uint32_t desc_offset;      // byte offset from DPU_MRAM_HEAP_POINTER
    uint32_t a_offset;         // byte offset from DPU_MRAM_HEAP_POINTER
    uint32_t b_offset;         // byte offset from DPU_MRAM_HEAP_POINTER
    uint32_t c_offset;         // byte offset from DPU_MRAM_HEAP_POINTER
    uint32_t desc_bytes;       // bytes transferred for descriptors
    uint32_t a_bytes;          // bytes transferred for A_pack
    uint32_t b_bytes;          // bytes transferred for B_pack
    uint32_t c_bytes;          // bytes transferred for C_pack
    uint32_t accum_mode;       // 0=fresh (zero C), 1=accumulate (add to existing MRAM C)
} dpu_arguments_t;

// Specific information for each DPU
struct dpu_info_t {
    uint32_t rows_per_dpu;
    uint32_t cols_per_dpu;
    uint32_t prev_rows_dpu;
    uint32_t prev_cols_dpu;
    uint32_t index;
    uint32_t j;
    uint32_t rows_per_dpu_pad;
    uint32_t cols_per_dpu_pad;
    uint32_t A_offset;
    uint32_t B_offset;
    uint32_t C_offset;
};
#include <stdio.h>
#include <stdarg.h>
#include <assert.h>

#define ANSI_COLOR_RED     "\x1b[31m"
#define ANSI_COLOR_GREEN   "\x1b[32m"
#define ANSI_COLOR_RESET   "\x1b[0m"
#endif
