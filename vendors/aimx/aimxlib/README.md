# AiMXlib

Small GEMM wrapper library for the AiMX PIM device API.

This first version provides:

- `aimx_gemm_bf16`: BF16 GEMM wrapper around `gemm(pim_args*, fpga_id)`.
- `aimx_gemm_f32`: convenience float32 input/output path with BF16 conversion.
- `aimx_gemm_plan_create`: prepared GEMM descriptor binary generation for a fixed shape.
- `aimx_gemm_plan_execute_*`: repeated execution using the prepared PIM descriptor binary.
- Automatic AiMX padding for `A`, `B`, bias, and `C`.
- Per-batch execution for batched inputs.
- `transb` support compatible with PGEMM-style `[batch, n, k]` B layout.

Build:

```bash
make
```

Run the smoke benchmark:

```bash
sudo ./bin/benchmark_gemm -b 1 -m 1 -k 256 -n 4096 -r 1 -v 0
```

The benchmark uses a prepared plan, so descriptor generation is done once before timing.

Shape notes:

- `k` must be a multiple of 256.
- `n` is padded internally to the AiMX chunk size.
- Device execution uses BF16 data.

Minimal C/C++ flow:

```c
aimx_gemm_config_t cfg = {
    .fpga_id = 0,
    .batch = 1,
    .m = 1,
    .k = 256,
    .n = 4096,
    .transb = 0,
    .bias_mode = AIMX_BIAS_SHARED,
};

aimx_gemm_plan_t *plan = NULL;
aimx_gemm_plan_create(&cfg, &plan);
aimx_gemm_plan_execute_f32(plan, A, B, bias, C);
aimx_gemm_plan_destroy(plan);
```
