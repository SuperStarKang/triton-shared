UPMEM vendor package
====================

This directory is the UPMEM package root for the portable PIMBackend layout.

Current contents:

```text
package.json
pgemm/
  PGEMM/
  dpu/
  lib/
  profiling/
  support/
binaries/
```

`pgemm/` contains the legacy UPMEM host runtime, DPU kernel source/binary, and
profiling utilities that previously lived at `/home/dlrkdals/Triton/pgemm`.

`adapter/upmem_pim_adapter.c` implements the PIM adapter ABI as a thin wrapper
around the existing PGEMM runtime. Build it from the UPMEM SDK environment:

```bash
./adapter/build_adapter.sh
```

The build produces:

```text
adapter/libupmem_pim_adapter.so
```
