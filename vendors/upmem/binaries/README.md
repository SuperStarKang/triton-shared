Place UPMEM prebuilt PIM binaries here, for example:

```text
gemm_int8_i32.dpu
```

The common PIMBackend does not inspect the binary format. The UPMEM adapter
library is responsible for loading and launching the binary.

The current legacy UPMEM binary is preserved under:

```text
../pgemm/dpu/gemm_dpu_triton
```

The old PGEMM host runtime is preserved under:

```text
../pgemm/lib/libPGEMM.so
```
