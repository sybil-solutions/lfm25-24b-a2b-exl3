#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH="${1:-sm_120}"
OUT_DIR="$ROOT/cubins"
if [[ "$ARCH" != "sm_120" ]]; then
  OUT_DIR="$ROOT/cubins/$ARCH"
  mkdir -p "$OUT_DIR"
fi
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
for base in lfm25_ops lfm25_attn_hd64 qwen36_moe_gemv qwen36_moe_grouped exl3_splitk exl3_gemv_fp32; do
  echo "Building ${base}_sm120.cu -> ${OUT_DIR}/${base}_sm120.cubin ($ARCH)"
  "$NVCC" -arch="$ARCH" -cubin -O3 --use_fast_math \
    -I"$ROOT/kernels/include" -I"$ROOT/kernels" \
    "$ROOT/kernels/${base}_sm120.cu" -o "$OUT_DIR/${base}_sm120.cubin"
done
echo "Done."
