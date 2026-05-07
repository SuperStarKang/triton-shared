/*
 * Persistent tile worker for Triton+PIM GEMM.
 *
 * Phase 2: Row-level A-row caching to mirror Triton's BLOCK_K accumulation.
 *
 * Old approach (per-element):
 *   for each output element (row, col):
 *     for k0 in 0..k_size step chunk_elems:
 *       load A[row, k0..] and B[col, k0..]   <- A loaded cols times per k-chunk
 *       acc += dot(A_slice, B_slice)
 *
 * New approach (row-level, mirrors Triton tl.dot):
 *   for each output row r (distributed across tasklets):
 *     acc_row[0..cols-1] = 0
 *     for k0 in 0..k_size step chunk_elems:   <- mirrors Triton BLOCK_K loop
 *       load A[r, k0..] -> cache_a             <- ONE load for ALL columns
 *       for each column c:
 *         load B[c, k0..] -> cache_b
 *         acc_row[c] += dot(cache_a, cache_b)  <- mirrors tl.dot accumulation
 *     write acc_row[0..cols-1] to MRAM C
 *
 * A-read reduction: cols-fold fewer MRAM reads for the A matrix.
 * Requirement: BN (cols) must be a multiple of CACHE_C_ELEMS (= 8/sizeof(T2))
 * for 8-byte-aligned DMA writes. All standard power-of-2 block sizes satisfy this.
 */
#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "../support/common.h"

__host dpu_arguments_t DPU_INPUT_ARGUMENTS;

/* Number of T2 elements that fit in one 8-byte DMA transfer. */
#define CACHE_C_ELEMS (8 / sizeof(T2))

BARRIER_INIT(my_barrier, NR_TASKLETS);

static uint32_t buffer_size;

__dma_aligned static pim_task_desc_t g_task_desc;

/* Round x up to the nearest multiple of 8. */
static uint32_t align8_u32(uint32_t x) {
  return (x + 7u) & ~7u;
}

/* Returns true when an MRAM address is not 8-byte aligned. */
static bool check_off(uint32_t address) {
  return (address % 8u) != 0u;
}

static void mram_write_s(const void *from, __mram_ptr void *to,
                         unsigned int nb_of_bytes) {
  if ((uint32_t)(DPU_MRAM_HEAP_POINTER) + (uint32_t)to + nb_of_bytes >
      62000000u) {
    printf("MRAM OVERFLOW\n");
    halt();
  }
  mram_write(from, to, nb_of_bytes);
}

/*
 * Shift the WRAM cache left by (address % 8) / sizeof(T) positions to correct
 * for a misaligned MRAM read.  The tail is filled from the next aligned block.
 */
static void lshift_cache(T *buffer, T *buffer_aux, uint32_t address) {
  unsigned int n = (address % 8u) / sizeof(T);
  unsigned int count = buffer_size / sizeof(T);
  unsigned int off;

  for (off = 0; off < count - n; ++off) {
    buffer[off] = buffer[off + n];
  }

  mram_read((__mram_ptr void const *)(address + buffer_size), buffer_aux, 8);
  for (off = 0; off < n; ++off) {
    buffer[count - (n - off)] = buffer_aux[off];
  }
}

int main() {
  unsigned int tasklet_id = me();
  uint32_t mram_base;
  uint32_t desc_base;
  uint32_t a_base;
  uint32_t b_base;
  uint32_t c_base;
  uint32_t task_idx;

  if (DPU_INPUT_ARGUMENTS.nr_of_dpus <= DPU_INPUT_ARGUMENTS.dpu_num) {
    return 0;
  }
  if (DPU_INPUT_ARGUMENTS.schedule_policy != PIM_SCHED_GLOBAL_TILE_STATIC) {
    return 0;
  }

  if (tasklet_id == 0) {
    mem_reset();
  }
  barrier_wait(&my_barrier);

  /*
   * buffer_size: bytes loaded from MRAM per DMA operation along the K axis.
   * Sized to hold one complete K-row worth of T elements, capped at 1 KiB.
   */
  buffer_size = DPU_INPUT_ARGUMENTS.k_size * (uint32_t)sizeof(T);
  buffer_size =
      (buffer_size % 8u) ? (buffer_size + 8u - buffer_size % 8u) : buffer_size;
  if (buffer_size > 1024u) {
    buffer_size = 1024u;
  }

  /* WRAM caches for one K-slice of A and one K-slice of B. */
  T *cache_a     = (T *)mem_alloc(buffer_size + 8u);
  T *cache_a_aux = (T *)mem_alloc(8u);
  T *cache_b     = (T *)mem_alloc(buffer_size + 8u);
  T *cache_b_aux = (T *)mem_alloc(8u);

  /*
   * Per-tasklet row accumulator.
   * Holds one complete output row (≤ bn elements of type T2).
   * Allocated with CACHE_C_ELEMS padding so the DMA write loop never
   * reads past the end of the buffer.
   */
  uint32_t acc_bytes =
      align8_u32((DPU_INPUT_ARGUMENTS.bn + (uint32_t)CACHE_C_ELEMS) *
                 (uint32_t)sizeof(T2));
  T2 *acc_row = (T2 *)mem_alloc(acc_bytes);

  if (!cache_a || !cache_a_aux || !cache_b || !cache_b_aux || !acc_row) {
    return 0;
  }

  mram_base = (uint32_t)(DPU_MRAM_HEAP_POINTER);
  desc_base = mram_base + DPU_INPUT_ARGUMENTS.desc_offset;
  a_base    = mram_base + DPU_INPUT_ARGUMENTS.a_offset;
  b_base    = mram_base + DPU_INPUT_ARGUMENTS.b_offset;
  c_base    = mram_base + DPU_INPUT_ARGUMENTS.c_offset;

  for (task_idx = 0; task_idx < DPU_INPUT_ARGUMENTS.task_count; ++task_idx) {

    /* Tasklet 0 fetches the tile descriptor; all tasklets wait for it. */
    if (tasklet_id == 0) {
      uint32_t desc_addr =
          desc_base + task_idx * (uint32_t)sizeof(pim_task_desc_t);
      mram_read((__mram_ptr void const *)desc_addr, &g_task_desc,
                sizeof(pim_task_desc_t));
    }
    barrier_wait(&my_barrier);

    uint32_t rows        = g_task_desc.rows;
    uint32_t cols        = g_task_desc.cols;
    uint32_t chunk_elems = buffer_size / (uint32_t)sizeof(T);
    uint32_t row;

    /*
     * Distribute output rows across tasklets (stride = NR_TASKLETS).
     *
     * For each owned row r:
     *   1. Zero acc_row[0..cols-1].
     *   2. K-dimension loop (chunk_elems elements per iteration):
     *        Load A[r, k0..k0+sub_chunk) → cache_a  (once for all columns)
     *        For each column c:
     *          Load B[c, k0..k0+sub_chunk) → cache_b
     *          acc_row[c] += dot(cache_a, cache_b, sub_chunk)
     *   3. Write acc_row → MRAM C tile at row r.
     */
    for (row = tasklet_id; row < rows; row += NR_TASKLETS) {
      uint32_t col;
      uint32_t k0;

      /* --- Step 1: initialize accumulator ---
       * accum_mode=0 (first K-chunk or full K): zero the row.
       * accum_mode=1 (subsequent K-chunks): load existing partial result
       * from MRAM so we add to it rather than overwrite it. */
      if (DPU_INPUT_ARGUMENTS.accum_mode == 0) {
        for (col = 0; col < cols; col++) {
          acc_row[col] = (T2)0;
        }
      } else {
        uint32_t c_row_base_ld =
            c_base + g_task_desc.c_offset +
            (uint32_t)((uint64_t)row * (uint64_t)cols * sizeof(T2));
        uint32_t loaded = 0;
        while (loaded < cols) {
          __dma_aligned T2 in_buf[CACHE_C_ELEMS];
          mram_read((__mram_ptr void const *)(c_row_base_ld +
                                              loaded * (uint32_t)sizeof(T2)),
                    in_buf, 8);
          uint32_t lane;
          for (lane = 0; lane < (uint32_t)CACHE_C_ELEMS; lane++) {
            if (loaded + lane < cols) {
              acc_row[loaded + lane] = in_buf[lane];
            }
          }
          loaded += (uint32_t)CACHE_C_ELEMS;
        }
      }

      /* --- Step 2: accumulate over K in WRAM-buffer-sized steps --- */
      for (k0 = 0; k0 < DPU_INPUT_ARGUMENTS.k_size; k0 += chunk_elems) {
        uint32_t sub_chunk = chunk_elems;
        if (k0 + sub_chunk > DPU_INPUT_ARGUMENTS.k_size) {
          sub_chunk = DPU_INPUT_ARGUMENTS.k_size - k0;
        }

        /*
         * Load A[row, k0 : k0+sub_chunk] into WRAM.
         * This single load is shared by the entire inner column loop below,
         * mirroring how Triton reuses the A tile across the N dimension inside
         * a single tl.dot call.
         */
        uint32_t addr_a =
            a_base + g_task_desc.a_offset +
            (uint32_t)((uint64_t)row *
                       (uint64_t)DPU_INPUT_ARGUMENTS.k_size * sizeof(T)) +
            (uint32_t)((uint64_t)k0 * sizeof(T));
        mram_read((__mram_ptr void const *)addr_a, cache_a, buffer_size);
        if (check_off(addr_a)) {
          lshift_cache(cache_a, cache_a_aux, addr_a);
        }

        /* For each output column: load B and accumulate the partial dot product. */
        for (col = 0; col < cols; col++) {
          uint32_t addr_b =
              b_base + g_task_desc.b_offset +
              (uint32_t)((uint64_t)col *
                         (uint64_t)DPU_INPUT_ARGUMENTS.k_size * sizeof(T)) +
              (uint32_t)((uint64_t)k0 * sizeof(T));
          mram_read((__mram_ptr void const *)addr_b, cache_b, buffer_size);
          if (check_off(addr_b)) {
            lshift_cache(cache_b, cache_b_aux, addr_b);
          }

          uint32_t i;
          for (i = 0; i < sub_chunk; i++) {
            acc_row[col] += (T2)cache_a[i] * (T2)cache_b[i];
          }
        }
      }

      /*
       * --- Step 3: write the completed row to MRAM ---
       *
       * Write in CACHE_C_ELEMS-element (8-byte) chunks.
       * c_row_base is 8-byte aligned when BN (cols) is even, which holds for
       * all standard power-of-2 block sizes.
       */
      uint32_t c_row_base =
          c_base + g_task_desc.c_offset +
          (uint32_t)((uint64_t)row * (uint64_t)cols * sizeof(T2));
      uint32_t written = 0;
      while (written < cols) {
        __dma_aligned T2 out_buf[CACHE_C_ELEMS];
        uint32_t lane;
        for (lane = 0; lane < (uint32_t)CACHE_C_ELEMS; lane++) {
          out_buf[lane] =
              (written + lane < cols) ? acc_row[written + lane] : (T2)0;
        }
        mram_write_s(out_buf,
                     (__mram_ptr void *)(c_row_base +
                                         written * (uint32_t)sizeof(T2)),
                     8);
        written += (uint32_t)CACHE_C_ELEMS;
      }
    }

    barrier_wait(&my_barrier);
  }

  return 0;
}
