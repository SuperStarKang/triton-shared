#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "$0")")"
cd "$SCRIPT_DIR"

mkdir -p lib dpu

# Build host shared library used by Triton PIM runtime.
gcc -g -fPIC -O3 $(dpu-pkg-config --cflags --libs dpu) -Isupport \
  -c \
  "$SCRIPT_DIR/PGEMM/triton_pim_launch.c" \
  "$SCRIPT_DIR/PGEMM/pim_globals.c"

gcc -g -shared -o "$SCRIPT_DIR/lib/libPGEMM.so" ./*.o -ldpu

# Build Triton-focused DPU binary.
dpu-upmem-dpurte-clang -Wall -Wextra -g -Isupport -O2 -DNR_TASKLETS=16 -DBL=10 \
  -o "$SCRIPT_DIR/dpu/gemm_dpu_triton" "$SCRIPT_DIR/dpu/task_basic_triton.c"

rm -f ./*.o

echo "Built: $SCRIPT_DIR/lib/libPGEMM.so"
echo "Built: $SCRIPT_DIR/dpu/gemm_dpu_triton"
