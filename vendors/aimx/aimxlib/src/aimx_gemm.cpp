#include "aimx_gemm.h"

#include <pim.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
struct exec_args {
    pim_args *_pim_args;
    int fpga_id;
};
int _pim_exec(struct exec_args in);
}

namespace {

constexpr int kRegSize = 16;
constexpr int kNumBanks = 16;
constexpr int kChannels = 16;
constexpr int kQChunk = kRegSize * kNumBanks;
constexpr int kChunk = kRegSize * kNumBanks * kChannels;
constexpr int kNBatchSizeTypes = 4;
constexpr uint32_t kPmmSize = 0x30000;
constexpr uint64_t kVaccOffset = 0x10000;
constexpr uint32_t kTypeSize = sizeof(uint16_t);
constexpr uint32_t kAluSize = 16;
constexpr uint32_t kPimWidth = kAluSize * kNumBanks * kTypeSize;

constexpr uint32_t bit(uint32_t n) {
    return 1u << n;
}

constexpr uint32_t kOpcodeAMask = bit(1);
constexpr uint32_t kOpcodeBMask = bit(2);
constexpr uint32_t kOpcodeCMask = bit(3);
constexpr uint32_t kOpcodeMatmul = bit(0) << 4;
constexpr uint32_t kOpcodeBc = bit(6) << 4;
constexpr uint32_t kOpcodePimMode = bit(8) << 4;
constexpr uint32_t kOpcodeTp = bit(9) << 4;
constexpr uint32_t kOpcodeBatchL = bit(11) << 4;
constexpr uint32_t kOpcodeBatchM = bit(12) << 4;
constexpr uint32_t kOpcodeBatchH = bit(13) << 4;
constexpr uint32_t kOpcodeStride = bit(14) << 4;

struct PimIsa32 {
    uint32_t next_l;
    uint32_t next_h;
    uint32_t src_l;
    uint32_t src_h;
    uint32_t dst_l;
    uint32_t dst_h;
    uint32_t len;
    uint32_t status;
} __attribute__((aligned(32)));

std::mutex g_init_mutex;
bool g_initialized = false;
thread_local std::string g_last_error;
thread_local aimx_exec_timing_t g_last_exec_timing = {};

using SteadyClock = std::chrono::steady_clock;
using TimePoint   = SteadyClock::time_point;

static double ms_between(TimePoint t0, TimePoint t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void set_error(const std::string &message) {
    g_last_error = message;
}

aimx_status_t fail(aimx_status_t status, const std::string &message) {
    set_error(message);
    return status;
}

int align_up(int value, int alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

bool checked_bytes(size_t elements, size_t elem_size, int *bytes_out) {
    if (elements > static_cast<size_t>(INT_MAX) / elem_size) {
        return false;
    }
    *bytes_out = static_cast<int>(elements * elem_size);
    return true;
}

void *pim_alloc_bytes(int bytes, int fpga_id) {
    struct malloc_args args = {};
    args.size = static_cast<size_t>(bytes);
    args.fpga_id = fpga_id;
    args.page_align_idx = 0;
    return _pim_malloc(args);
}

void *pim_alloc_bytes_aligned(int bytes, int fpga_id, int page_align_idx) {
    struct malloc_args args = {};
    args.size = static_cast<size_t>(bytes);
    args.fpga_id = fpga_id;
    args.page_align_idx = page_align_idx;
    return _pim_malloc(args);
}

void pim_free_ptr(void *ptr, int fpga_id) {
    if (!ptr) {
        return;
    }
    struct addr_args args = {};
    args.addr = ptr;
    args.fpga_id = fpga_id;
    args.real_free = false;
    _pim_free(args);
}

aimx_status_t validate_config(const aimx_gemm_config_t *config) {
    if (!config) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "config is null");
    }
    if (config->batch <= 0 || config->m <= 0 || config->k <= 0 || config->n <= 0) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "batch, m, k, and n must be positive");
    }
    if (config->k % kQChunk != 0) {
        std::ostringstream oss;
        oss << "AiMX GEMM requires k to be a multiple of " << kQChunk;
        return fail(AIMX_ERR_UNSUPPORTED_SHAPE, oss.str());
    }
    if (config->bias_mode < AIMX_BIAS_NONE || config->bias_mode > AIMX_BIAS_BATCHED) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "invalid bias mode");
    }
    return AIMX_OK;
}

uint64_t aimx_va_to_pa(uint64_t addr, int fpga_id) {
    struct va_args args = {};
    args.addr = addr;
    args.fpga_id = fpga_id;
    return _mVA2PA(args);
}

uint32_t batch_opcode(uint32_t batch_size) {
    switch (batch_size) {
        case 1:
            return 0;
        case 2:
            return kOpcodeBatchL;
        case 4:
            return kOpcodeBatchM;
        case 8:
            return kOpcodeBatchM | kOpcodeBatchL;
        case 16:
            return kOpcodeBatchH;
        default:
            return 0;
    }
}

void emit_instr(std::vector<PimIsa32> &code,
                uint32_t *idx,
                uint64_t *next,
                uint64_t src,
                uint64_t dst,
                uint32_t length,
                uint32_t opcode) {
    for (uint32_t ch = 0; ch < kChannels; ++ch) {
        PimIsa32 &instr = code[*idx];
        instr.next_l = static_cast<uint32_t>(*next & 0xffffffffu);
        instr.next_h = static_cast<uint32_t>(*next >> 32);
        instr.src_l = static_cast<uint32_t>(src & 0xffffffffu);
        instr.src_h = static_cast<uint32_t>(src >> 32);
        instr.dst_l = static_cast<uint32_t>(dst & 0xffffffffu);
        instr.dst_h = static_cast<uint32_t>(dst >> 32);
        instr.len = length;
        instr.status = opcode;
        ++(*idx);
    }
    *next += 0x20 * kChannels;
}

void pack_a(const uint16_t *src, uint16_t *dst, int m, int k, int padded_k) {
    for (int row = 0; row < m; ++row) {
        std::memcpy(dst + static_cast<size_t>(row) * padded_k,
                    src + static_cast<size_t>(row) * k,
                    static_cast<size_t>(k) * sizeof(uint16_t));
    }
}

void pack_b(const uint16_t *src, uint16_t *dst, int k, int n, int padded_n, bool transb) {
    if (transb) {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < k; ++row) {
                dst[static_cast<size_t>(row) * padded_n + col] =
                    src[static_cast<size_t>(col) * k + row];
            }
        }
        return;
    }

    for (int row = 0; row < k; ++row) {
        std::memcpy(dst + static_cast<size_t>(row) * padded_n,
                    src + static_cast<size_t>(row) * n,
                    static_cast<size_t>(n) * sizeof(uint16_t));
    }
}

void unpack_c(const uint16_t *src, uint16_t *dst, int m, int n, int padded_n) {
    for (int row = 0; row < m; ++row) {
        std::memcpy(dst + static_cast<size_t>(row) * n,
                    src + static_cast<size_t>(row) * padded_n,
                    static_cast<size_t>(n) * sizeof(uint16_t));
    }
}

aimx_status_t transfer_to_pim(void *pim_dst, const void *host_src, int bytes, int fpga_id) {
    if (datacopy_cpu2pim(pim_dst, host_src, bytes, fpga_id) < 0) {
        return fail(AIMX_ERR_TRANSFER, "datacopy_cpu2pim failed");
    }
    return AIMX_OK;
}

aimx_status_t transfer_from_pim(void *host_dst, const void *pim_src, int bytes, int fpga_id) {
    if (datacopy_pim2cpu(host_dst, pim_src, bytes, fpga_id) < 0) {
        return fail(AIMX_ERR_TRANSFER, "datacopy_pim2cpu failed");
    }
    return AIMX_OK;
}

struct PimBuffers {
    uint16_t *a = nullptr;
    uint16_t *b = nullptr;
    uint16_t *bias = nullptr;
    uint16_t *c = nullptr;
    int fpga_id = 0;

    ~PimBuffers() {
        pim_free_ptr(a, fpga_id);
        pim_free_ptr(b, fpga_id);
        pim_free_ptr(bias, fpga_id);
        pim_free_ptr(c, fpga_id);
    }
};

struct PreparedBuffers : PimBuffers {
    uint16_t *src_a_layout = nullptr;
    uint64_t *pmm = nullptr;
    PimIsa32 *code = nullptr;

    ~PreparedBuffers() {
        pim_free_ptr(src_a_layout, fpga_id);
        pim_free_ptr(pmm, fpga_id);
        pim_free_ptr(code, fpga_id);
    }
};

}  // namespace

struct aimx_gemm_plan {
    aimx_gemm_config_t config = {};
    int padded_k = 0;
    int padded_n = 0;
    int a_bytes = 0;
    int b_bytes = 0;
    int bias_bytes = 0;
    int c_bytes = 0;
    int desc_bytes = 0;
    uint32_t desc_count = 0;
    uint64_t desc_last = 0;
    PreparedBuffers pim;
    std::vector<uint16_t> host_a;
    std::vector<uint16_t> host_b;
    std::vector<uint16_t> host_bias;
    std::vector<uint16_t> host_c;
    std::vector<PimIsa32> host_code;
    pim_args args = {};
};

uint16_t aimx_float_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float aimx_bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

aimx_status_t aimx_init(int fpga_id) {
    (void)fpga_id;
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_initialized) {
        return AIMX_OK;
    }
    if (init_pim_drv() < 0) {
        return fail(AIMX_ERR_DRIVER_INIT, "init_pim_drv failed");
    }
    g_initialized = true;
    set_error("");
    return AIMX_OK;
}

aimx_status_t aimx_gemm_plan_create(const aimx_gemm_config_t *config,
                                    aimx_gemm_plan_t **plan_out) {
    aimx_status_t status = validate_config(config);
    if (status != AIMX_OK) {
        return status;
    }
    if (!plan_out) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "plan_out is null");
    }
    *plan_out = nullptr;

    status = aimx_init(config->fpga_id);
    if (status != AIMX_OK) {
        return status;
    }

    std::unique_ptr<aimx_gemm_plan_t> plan(new (std::nothrow) aimx_gemm_plan_t());
    if (!plan) {
        return fail(AIMX_ERR_ALLOC, "failed to allocate GEMM plan");
    }

    plan->config = *config;
    plan->padded_k = align_up(config->k, kChunk);
    plan->padded_n = align_up(config->n, kChunk);

    const size_t a_packed_elements = static_cast<size_t>(config->m) * plan->padded_k;
    const size_t b_packed_elements = static_cast<size_t>(config->k) * plan->padded_n;
    const size_t bias_packed_elements = static_cast<size_t>(plan->padded_n);
    const size_t c_packed_elements = static_cast<size_t>(config->m) * plan->padded_n;

    if (!checked_bytes(a_packed_elements, sizeof(uint16_t), &plan->a_bytes) ||
        !checked_bytes(b_packed_elements, sizeof(uint16_t), &plan->b_bytes) ||
        !checked_bytes(bias_packed_elements, sizeof(uint16_t), &plan->bias_bytes) ||
        !checked_bytes(c_packed_elements, sizeof(uint16_t), &plan->c_bytes)) {
        return fail(AIMX_ERR_SIZE_OVERFLOW, "packed tensor size exceeds AiMX transfer limit");
    }

    uint32_t batch_size_cnt[kNBatchSizeTypes] = {};
    uint32_t remainder = static_cast<uint32_t>(config->m);
    for (int i = kNBatchSizeTypes - 1; i >= 0; --i) {
        batch_size_cnt[i] = remainder / (1u << i);
        remainder %= (1u << i);
    }

    size_t desc_count = 0;
    for (int i = 0; i < kNBatchSizeTypes; ++i) {
        const uint32_t row_batch = 1u << i;
        const uint32_t r_loop_var =
            (static_cast<uint32_t>(plan->padded_n) * kTypeSize) /
            (kPimWidth * kChannels / row_batch);
        desc_count += static_cast<size_t>(
            2 * (config->k / kQChunk) +
            (r_loop_var * (config->k * row_batch) / kQChunk) +
            (r_loop_var * (config->k * row_batch) / kQChunk) +
            r_loop_var +
            r_loop_var) * kChannels * batch_size_cnt[i];
    }
    if (!checked_bytes(desc_count, sizeof(PimIsa32), &plan->desc_bytes)) {
        return fail(AIMX_ERR_SIZE_OVERFLOW, "descriptor binary is too large");
    }
    plan->desc_count = static_cast<uint32_t>(desc_count);

    plan->host_a.assign(a_packed_elements, 0);
    plan->host_b.assign(b_packed_elements, 0);
    plan->host_bias.assign(bias_packed_elements, 0);
    plan->host_c.assign(c_packed_elements, 0);
    plan->host_code.assign(desc_count, PimIsa32{});

    const int fpga_id = config->fpga_id;
    plan->pim.fpga_id = fpga_id;
    plan->pim.a = static_cast<uint16_t *>(pim_alloc_bytes(plan->a_bytes, fpga_id));
    plan->pim.b = static_cast<uint16_t *>(pim_alloc_bytes(plan->b_bytes, fpga_id));
    plan->pim.bias = static_cast<uint16_t *>(pim_alloc_bytes(plan->bias_bytes, fpga_id));
    plan->pim.c = static_cast<uint16_t *>(pim_alloc_bytes(plan->c_bytes, fpga_id));
    plan->pim.src_a_layout = static_cast<uint16_t *>(
        pim_alloc_bytes(static_cast<int>(sizeof(uint16_t) * static_cast<size_t>(config->m) * config->k * kChannels), fpga_id));
    plan->pim.pmm = static_cast<uint64_t *>(pim_alloc_bytes_aligned(kPmmSize, fpga_id, 7));
    plan->pim.code = static_cast<PimIsa32 *>(pim_alloc_bytes(plan->desc_bytes, fpga_id));
    if (!plan->pim.a || !plan->pim.b || !plan->pim.bias || !plan->pim.c ||
        !plan->pim.src_a_layout || !plan->pim.pmm || !plan->pim.code) {
        return fail(AIMX_ERR_ALLOC, "pim_malloc failed");
    }

    const uint64_t src_a_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.a), fpga_id);
    const uint64_t src_b_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.b), fpga_id);
    const uint64_t bias_base_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.bias), fpga_id);
    const uint64_t dst_c_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.c), fpga_id);
    const uint64_t src_a_layout_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.src_a_layout), fpga_id);
    const uint64_t pmm_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.pmm), fpga_id);
    const uint64_t code_pa = aimx_va_to_pa(reinterpret_cast<uint64_t>(plan->pim.code), fpga_id);

    uint32_t desc_idx = 0;
    uint64_t next_desc = code_pa + 0x20 * kChannels;
    uint32_t row_idx = 0;

    for (int i = kNBatchSizeTypes - 1; i >= 0; --i) {
        const uint32_t row_batch = 1u << i;
        const uint32_t opcode_batch = batch_opcode(row_batch);
        const uint32_t r_loop_var =
            (static_cast<uint32_t>(plan->padded_n) * kTypeSize) /
            (kPimWidth * kChannels / row_batch);
        const uint32_t a_len = 512 * kChannels;

        for (uint32_t p = row_idx; p < row_idx + row_batch * batch_size_cnt[i]; p += row_batch) {
            for (uint32_t q = 0; q < static_cast<uint32_t>(config->k); q += kQChunk) {
                const uint64_t a_off =
                    (q * kTypeSize) + (static_cast<uint64_t>(p) * plan->padded_k * kTypeSize);
                const uint64_t a_pa = src_a_pa + a_off;
                emit_instr(plan->host_code, &desc_idx, &next_desc,
                           a_pa | ((static_cast<uint64_t>(plan->padded_k) * kTypeSize) << 40),
                           0x0,
                           512,
                           kOpcodePimMode | opcode_batch | kOpcodeStride);
                emit_instr(plan->host_code, &desc_idx, &next_desc,
                           0x0,
                           src_a_layout_pa +
                               (512 * row_batch * kChannels) * (q / kQChunk) +
                               static_cast<uint64_t>(p) * config->k * kTypeSize * kChannels,
                           512 * row_batch * kChannels,
                           kOpcodeBc | kOpcodeTp | opcode_batch);
            }
        }

        for (uint32_t p = row_idx; p < row_idx + row_batch * batch_size_cnt[i]; p += row_batch) {
            for (uint32_t r = 0; r < r_loop_var; ++r) {
                const uint64_t bias_off = static_cast<uint64_t>(r) * kPimWidth * kChannels / row_batch;
                emit_instr(plan->host_code, &desc_idx, &next_desc,
                           bias_base_pa + bias_off,
                           (pmm_pa + kVaccOffset) |
                               ((static_cast<uint64_t>(kPimWidth) * kChannels / row_batch) << 40),
                           kPimWidth * kChannels / row_batch,
                           kOpcodeStride | opcode_batch);

                for (uint32_t q = 0; q < static_cast<uint32_t>(config->k); q += (kQChunk / row_batch)) {
                    const uint64_t a_off =
                        (512 * kChannels) * (q / (kQChunk / row_batch)) +
                        static_cast<uint64_t>(p) * config->k * kTypeSize * kChannels;
                    const uint64_t b_off =
                        static_cast<uint64_t>(r) * (kPimWidth * kChannels / row_batch) +
                        static_cast<uint64_t>(q) * plan->padded_n * kTypeSize;
                    emit_instr(plan->host_code, &desc_idx, &next_desc,
                               src_a_layout_pa + a_off,
                               0,
                               a_len,
                               kOpcodeAMask | kOpcodeMatmul | kOpcodePimMode | opcode_batch);
                    emit_instr(plan->host_code, &desc_idx, &next_desc,
                               (src_b_pa + b_off) |
                                   ((static_cast<uint64_t>(plan->padded_n) * kTypeSize) << 40),
                               0,
                               256 * kChannels * kTypeSize / row_batch,
                               kOpcodeBMask | kOpcodeMatmul | kOpcodePimMode |
                                   kOpcodeStride | opcode_batch);
                }

                const uint64_t c_off =
                    static_cast<uint64_t>(r) * (kPimWidth / row_batch) * kChannels +
                    static_cast<uint64_t>(p) * plan->padded_n * kTypeSize;
                emit_instr(plan->host_code, &desc_idx, &next_desc,
                           (pmm_pa + kVaccOffset) |
                               ((static_cast<uint64_t>(kChannels) * kPimWidth / row_batch) << 40),
                           (dst_c_pa + c_off) |
                               ((static_cast<uint64_t>(plan->padded_n) * kTypeSize) << 40),
                           kNumBanks * kChannels * kAluSize * kTypeSize / row_batch,
                           kOpcodeCMask | kOpcodeMatmul | kOpcodeStride | opcode_batch);
            }
        }
        row_idx += row_batch * batch_size_cnt[i];
    }

    if (desc_idx != plan->desc_count) {
        return fail(AIMX_ERR_EXEC, "descriptor count mismatch during plan creation");
    }

    status = transfer_to_pim(plan->pim.code, plan->host_code.data(), plan->desc_bytes, fpga_id);
    if (status != AIMX_OK) {
        return status;
    }

    std::memset(&plan->args, 0, sizeof(plan->args));
    plan->args.srcA_va = reinterpret_cast<uint64_t>(plan->pim.a);
    plan->args.srcB_va = reinterpret_cast<uint64_t>(plan->pim.b);
    plan->args.bias_va = reinterpret_cast<uint64_t>(plan->pim.bias);
    plan->args.dstC_va = reinterpret_cast<uint64_t>(plan->pim.c);
    plan->args.srcA_size = static_cast<uint32_t>(plan->a_bytes);
    plan->args.srcB_size = static_cast<uint32_t>(plan->b_bytes);
    plan->args.dstC_size = static_cast<uint32_t>(plan->c_bytes);
    plan->args.p_size = static_cast<uint32_t>(config->m);
    plan->args.q_size = static_cast<uint32_t>(config->k);
    plan->args.r_size = static_cast<uint32_t>(plan->padded_n);
    plan->args.pmm_base_addr = reinterpret_cast<uint64_t>(plan->pim.pmm);
    plan->args.vecA_buf = reinterpret_cast<uint64_t>(plan->pim.src_a_layout);
    plan->args.desc_base_va = reinterpret_cast<uint64_t>(plan->pim.code);
    plan->args.desc_base_pa = code_pa;
    plan->args.desc_idx = plan->desc_count - 1;
    plan->args.desc_last = next_desc - 0x20 * kChannels * 2;
    plan->desc_last = plan->args.desc_last;

    *plan_out = plan.release();
    set_error("");
    return AIMX_OK;
}

void aimx_gemm_plan_destroy(aimx_gemm_plan_t *plan) {
    delete plan;
}

aimx_status_t aimx_gemm_plan_execute_bf16(aimx_gemm_plan_t *plan,
                                          const uint16_t *a,
                                          const uint16_t *b,
                                          const uint16_t *bias,
                                          uint16_t *c) {
    if (!plan) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "plan is null");
    }
    const aimx_gemm_config_t *config = &plan->config;
    if (!a || !b || !c) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "a, b, and c must be non-null");
    }
    if (config->bias_mode != AIMX_BIAS_NONE && !bias) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "bias is required for the selected bias mode");
    }

    const int fpga_id = config->fpga_id;
    g_last_exec_timing = {};  /* reset per-call accumulator */

    for (int batch = 0; batch < config->batch; ++batch) {
        const uint16_t *batch_a = a + static_cast<size_t>(batch) * config->m * config->k;
        const uint16_t *batch_b = b + static_cast<size_t>(batch) * config->k * config->n;
        if (config->transb) {
            batch_b = b + static_cast<size_t>(batch) * config->n * config->k;
        }

        /* ── h2d phase: CPU packing + host→FPGA DMA ────────────────── */
        TimePoint t_h2d = SteadyClock::now();

        std::fill(plan->host_a.begin(), plan->host_a.end(), 0);
        std::fill(plan->host_b.begin(), plan->host_b.end(), 0);
        std::fill(plan->host_bias.begin(), plan->host_bias.end(), 0);
        std::fill(plan->host_c.begin(), plan->host_c.end(), 0);

        pack_a(batch_a, plan->host_a.data(), config->m, config->k, plan->padded_k);
        pack_b(batch_b, plan->host_b.data(), config->k, config->n, plan->padded_n, config->transb != 0);

        if (config->bias_mode == AIMX_BIAS_SHARED) {
            std::memcpy(plan->host_bias.data(), bias, static_cast<size_t>(config->n) * sizeof(uint16_t));
        } else if (config->bias_mode == AIMX_BIAS_BATCHED) {
            const uint16_t *batch_bias = bias + static_cast<size_t>(batch) * config->n;
            std::memcpy(plan->host_bias.data(), batch_bias, static_cast<size_t>(config->n) * sizeof(uint16_t));
        }

        aimx_status_t status = transfer_to_pim(plan->pim.a, plan->host_a.data(), plan->a_bytes, fpga_id);
        if (status != AIMX_OK) { return status; }
        status = transfer_to_pim(plan->pim.b, plan->host_b.data(), plan->b_bytes, fpga_id);
        if (status != AIMX_OK) { return status; }
        status = transfer_to_pim(plan->pim.bias, plan->host_bias.data(), plan->bias_bytes, fpga_id);
        if (status != AIMX_OK) { return status; }
        status = transfer_to_pim(plan->pim.c, plan->host_c.data(), plan->c_bytes, fpga_id);
        if (status != AIMX_OK) { return status; }

        /* ── compute phase: FPGA kernel ─────────────────────────────── */
        TimePoint t_exec = SteadyClock::now();

        struct exec_args exec = {};
        exec._pim_args = &plan->args;
        exec.fpga_id = fpga_id;
        if (_pim_exec(exec) < 0) {
            return fail(AIMX_ERR_EXEC, "pim_exec failed");
        }

        /* ── d2h phase: FPGA→host DMA + CPU unpack ──────────────────── */
        TimePoint t_d2h = SteadyClock::now();

        status = transfer_from_pim(plan->host_c.data(), plan->pim.c, plan->c_bytes, fpga_id);
        if (status != AIMX_OK) { return status; }
        unpack_c(plan->host_c.data(),
                 c + static_cast<size_t>(batch) * config->m * config->n,
                 config->m,
                 config->n,
                 plan->padded_n);

        TimePoint t_end = SteadyClock::now();

        g_last_exec_timing.h2d_ms  += ms_between(t_h2d,  t_exec);
        g_last_exec_timing.exec_ms += ms_between(t_exec,  t_d2h);
        g_last_exec_timing.d2h_ms  += ms_between(t_d2h,  t_end);
    }

    set_error("");
    return AIMX_OK;
}

aimx_status_t aimx_gemm_plan_execute_f32(aimx_gemm_plan_t *plan,
                                         const float *a,
                                         const float *b,
                                         const float *bias,
                                         float *c) {
    if (!plan) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "plan is null");
    }
    const aimx_gemm_config_t *config = &plan->config;
    if (!a || !b || !c) {
        return fail(AIMX_ERR_INVALID_ARGUMENT, "a, b, and c must be non-null");
    }

    const size_t a_elements = static_cast<size_t>(config->batch) * config->m * config->k;
    const size_t b_elements = static_cast<size_t>(config->batch) *
                              (config->transb ? config->n * config->k : config->k * config->n);
    const size_t bias_elements = config->bias_mode == AIMX_BIAS_BATCHED
                                     ? static_cast<size_t>(config->batch) * config->n
                                     : static_cast<size_t>(config->n);
    const size_t c_elements = static_cast<size_t>(config->batch) * config->m * config->n;

    std::vector<uint16_t> a_bf16(a_elements);
    std::vector<uint16_t> b_bf16(b_elements);
    std::vector<uint16_t> bias_bf16;
    std::vector<uint16_t> c_bf16(c_elements);

    for (size_t i = 0; i < a_elements; ++i) {
        a_bf16[i] = aimx_float_to_bf16(a[i]);
    }
    for (size_t i = 0; i < b_elements; ++i) {
        b_bf16[i] = aimx_float_to_bf16(b[i]);
    }
    if (config->bias_mode != AIMX_BIAS_NONE) {
        if (!bias) {
            return fail(AIMX_ERR_INVALID_ARGUMENT, "bias is required for the selected bias mode");
        }
        bias_bf16.resize(bias_elements);
        for (size_t i = 0; i < bias_elements; ++i) {
            bias_bf16[i] = aimx_float_to_bf16(bias[i]);
        }
    }

    aimx_status_t status = aimx_gemm_plan_execute_bf16(plan,
                                                       a_bf16.data(),
                                                       b_bf16.data(),
                                                       bias_bf16.empty() ? nullptr : bias_bf16.data(),
                                                       c_bf16.data());
    if (status != AIMX_OK) {
        return status;
    }

    for (size_t i = 0; i < c_elements; ++i) {
        c[i] = aimx_bf16_to_float(c_bf16[i]);
    }
    return AIMX_OK;
}

aimx_status_t aimx_gemm_bf16(const uint16_t *a,
                             const uint16_t *b,
                             const uint16_t *bias,
                             uint16_t *c,
                             const aimx_gemm_config_t *config) {
    aimx_gemm_plan_t *plan = nullptr;
    aimx_status_t status = aimx_gemm_plan_create(config, &plan);
    if (status != AIMX_OK) {
        return status;
    }
    status = aimx_gemm_plan_execute_bf16(plan, a, b, bias, c);
    aimx_gemm_plan_destroy(plan);
    return status;
}

aimx_status_t aimx_gemm_f32(const float *a,
                            const float *b,
                            const float *bias,
                            float *c,
                            const aimx_gemm_config_t *config) {
    aimx_gemm_plan_t *plan = nullptr;
    aimx_status_t status = aimx_gemm_plan_create(config, &plan);
    if (status != AIMX_OK) {
        return status;
    }
    status = aimx_gemm_plan_execute_f32(plan, a, b, bias, c);
    aimx_gemm_plan_destroy(plan);
    return AIMX_OK;
}

void aimx_get_last_exec_timing(aimx_exec_timing_t *out) {
    if (out) {
        *out = g_last_exec_timing;
    }
}

const char *aimx_last_error(void) {
    return g_last_error.c_str();
}
