#!/bin/bash
# Build libaimx_pim_adapter.so
#
# Environment variables (all optional — defaults shown below):
#   AIMXLIB  path to aimxlib root   (default: vendors/aimx/aimxlib, relative to this script)
#   PIM_SW   path to pim_sw root    (default: /home/yonsei_park/pim_aimx_sw/pim_sw)
#   OUT_DIR  output directory       (default: directory of this script)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

AIMXLIB="${AIMXLIB:-${SCRIPT_DIR}/../aimxlib}"
PIM_SW="${PIM_SW:-/home/yonsei_park/pim_aimx_sw/pim_sw}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}}"

echo "[build_adapter] AIMXLIB = ${AIMXLIB}"
echo "[build_adapter] PIM_SW  = ${PIM_SW}"
echo "[build_adapter] OUT_DIR = ${OUT_DIR}"

# Verify required paths exist before compiling.
for path in \
    "${AIMXLIB}/include/aimx_gemm.h" \
    "${AIMXLIB}/lib/libaimxgemm.so" \
    "${PIM_SW}/lib/libpim.so"; do
  if [ ! -e "${path}" ]; then
    echo "[build_adapter] ERROR: required file not found: ${path}" >&2
    exit 1
  fi
done

gcc -shared -fPIC -std=c11 -O2 \
    -I"${SCRIPT_DIR}" \
    -I"${AIMXLIB}/include" \
    "${SCRIPT_DIR}/aimx_pim_adapter.c" \
    -L"${AIMXLIB}/lib" -laimxgemm \
    -L"${PIM_SW}/lib" -lpim \
    -Wl,-rpath,"${AIMXLIB}/lib" \
    -Wl,-rpath,"${PIM_SW}/lib" \
    -lpthread \
    -o "${OUT_DIR}/libaimx_pim_adapter.so"

echo "[build_adapter] OK: ${OUT_DIR}/libaimx_pim_adapter.so"
