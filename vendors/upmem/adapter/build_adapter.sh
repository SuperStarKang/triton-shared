#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "$0")")"

gcc -g -fPIC -O2 -shared \
  -o "$SCRIPT_DIR/libupmem_pim_adapter.so" \
  "$SCRIPT_DIR/upmem_pim_adapter.c" \
  -ldl

echo "Built: $SCRIPT_DIR/libupmem_pim_adapter.so"
