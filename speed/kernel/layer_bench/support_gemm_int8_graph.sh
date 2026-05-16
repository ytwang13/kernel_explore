#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PATCH_DIR="$SCRIPT_DIR/gemm_int8_graph_patch"
GEMM_INT8_DIR="$(cd "$SCRIPT_DIR/../../third_party/gemm_int8" && pwd)"

if [ ! -d "$GEMM_INT8_DIR/csrc/kernels" ] || [ ! -d "$GEMM_INT8_DIR/gemm_int8" ]; then
  echo "ERROR: $GEMM_INT8_DIR does not look like a gemm_int8 clone/root." >&2
  exit 1
fi

install -D -m 0644 "$PATCH_DIR/csrc/kernels/bindings.cpp" "$GEMM_INT8_DIR/csrc/kernels/bindings.cpp"
install -D -m 0644 "$PATCH_DIR/csrc/kernels/gemm.cu" "$GEMM_INT8_DIR/csrc/kernels/gemm.cu"
install -D -m 0644 "$PATCH_DIR/csrc/kernels/include/gemm.h" "$GEMM_INT8_DIR/csrc/kernels/include/gemm.h"
install -D -m 0644 "$PATCH_DIR/gemm_int8/__init__.py" "$GEMM_INT8_DIR/gemm_int8/__init__.py"
