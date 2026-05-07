Place AiMX prebuilt PIM binaries here, for example:

```text
gemm_int8_i32.bin
```

The common PIMBackend does not inspect the binary format. The AiMX adapter
library is responsible for loading and launching the binary.
