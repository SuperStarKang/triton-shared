#include "aimx_gemm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void usage(const char *argv0) {
    std::printf("Usage: %s [-b batch] [-m M] [-k K] [-n N] [-r reps] [-f fpga_id] [-t transb] [-v 0|1]\n", argv0);
}

float rand_float(std::mt19937 &rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(rng);
}

void cpu_gemm(const std::vector<float> &a,
              const std::vector<float> &b,
              const std::vector<float> &bias,
              std::vector<float> &c,
              const aimx_gemm_config_t &cfg) {
    for (int batch = 0; batch < cfg.batch; ++batch) {
        const float *batch_a = a.data() + static_cast<size_t>(batch) * cfg.m * cfg.k;
        const float *batch_b = b.data() + static_cast<size_t>(batch) *
                                            (cfg.transb ? cfg.n * cfg.k : cfg.k * cfg.n);
        const float *batch_bias = nullptr;
        if (cfg.bias_mode == AIMX_BIAS_SHARED) {
            batch_bias = bias.data();
        } else if (cfg.bias_mode == AIMX_BIAS_BATCHED) {
            batch_bias = bias.data() + static_cast<size_t>(batch) * cfg.n;
        }
        float *batch_c = c.data() + static_cast<size_t>(batch) * cfg.m * cfg.n;

        for (int i = 0; i < cfg.m; ++i) {
            for (int j = 0; j < cfg.n; ++j) {
                float acc = batch_bias ? batch_bias[j] : 0.0f;
                for (int kk = 0; kk < cfg.k; ++kk) {
                    const float av = batch_a[static_cast<size_t>(i) * cfg.k + kk];
                    const float bv = cfg.transb
                                         ? batch_b[static_cast<size_t>(j) * cfg.k + kk]
                                         : batch_b[static_cast<size_t>(kk) * cfg.n + j];
                    acc += av * bv;
                }
                batch_c[static_cast<size_t>(i) * cfg.n + j] = acc;
            }
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    aimx_gemm_config_t cfg = {};
    cfg.fpga_id = 0;
    cfg.batch = 1;
    cfg.m = 1;
    cfg.k = 256;
    cfg.n = 4096;
    cfg.transb = 0;
    cfg.bias_mode = AIMX_BIAS_SHARED;

    int reps = 1;
    int validate = 0;

    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            usage(argv[0]);
            return 1;
        }
        if (std::strcmp(argv[i], "-b") == 0) {
            cfg.batch = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-m") == 0) {
            cfg.m = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-k") == 0) {
            cfg.k = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-n") == 0) {
            cfg.n = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-r") == 0) {
            reps = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-f") == 0) {
            cfg.fpga_id = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-t") == 0) {
            cfg.transb = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "-v") == 0) {
            validate = std::atoi(argv[i + 1]);
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (reps <= 0) {
        reps = 1;
    }

    const size_t a_elements = static_cast<size_t>(cfg.batch) * cfg.m * cfg.k;
    const size_t b_elements = static_cast<size_t>(cfg.batch) *
                              (cfg.transb ? cfg.n * cfg.k : cfg.k * cfg.n);
    const size_t c_elements = static_cast<size_t>(cfg.batch) * cfg.m * cfg.n;

    std::mt19937 rng(1);
    std::vector<float> a(a_elements);
    std::vector<float> b(b_elements);
    std::vector<float> bias(static_cast<size_t>(cfg.n));
    std::vector<float> c(c_elements, 0.0f);

    for (float &value : a) {
        value = rand_float(rng, -0.01f, 0.01f);
    }
    for (float &value : b) {
        value = rand_float(rng, -0.25f, 0.25f);
    }
    for (float &value : bias) {
        value = rand_float(rng, -0.01f, 0.01f);
    }

    double total_ms = 0.0;
    aimx_gemm_plan_t *plan = nullptr;
    aimx_status_t status = aimx_gemm_plan_create(&cfg, &plan);
    if (status != AIMX_OK) {
        std::fprintf(stderr, "aimx_gemm_plan_create failed: %s\n", aimx_last_error());
        return 1;
    }

    for (int rep = 0; rep < reps; ++rep) {
        auto start = std::chrono::steady_clock::now();
        status = aimx_gemm_plan_execute_f32(plan, a.data(), b.data(), bias.data(), c.data());
        auto end = std::chrono::steady_clock::now();
        if (status != AIMX_OK) {
            std::fprintf(stderr, "aimx_gemm_plan_execute_f32 failed: %s\n", aimx_last_error());
            aimx_gemm_plan_destroy(plan);
            return 1;
        }
        total_ms += std::chrono::duration<double, std::milli>(end - start).count();
    }
    aimx_gemm_plan_destroy(plan);

    std::printf("AiMX GEMM b=%d m=%d k=%d n=%d transb=%d reps=%d avg_ms=%.3f\n",
                cfg.batch, cfg.m, cfg.k, cfg.n, cfg.transb, reps, total_ms / reps);

    if (validate) {
        std::vector<float> ref(c_elements, 0.0f);
        cpu_gemm(a, b, bias, ref, cfg);
        float max_abs = 0.0f;
        for (size_t i = 0; i < c_elements; ++i) {
            max_abs = std::max(max_abs, std::fabs(ref[i] - c[i]));
        }
        std::printf("CPU float reference max_abs_diff=%.6f\n", max_abs);
    }

    return 0;
}
