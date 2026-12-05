#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export CUDA_VISIBLE_DEVICES="${1:?Pass the GPU UUID for the profiling run}"
export FK_FUSED_MQA_TOPK_LIB="$PWD/fused_mqa_topk_lineinfo.so"
exec /mnt/xds/sfs/ncu2631/ncu \
  --set full \
  --nvtx --nvtx-include pr60618_fused_kv130000_prefix117000_q13000_top2048/ \
  --kernel-name regex:fused_mqa_topk_fp8_prefill_kernel --launch-count 1 \
  --replay-mode application --cache-control none --clock-control none \
  --import-source yes \
  --source-folders "$PWD/vllm,$PWD/cutlass_vllm/include,$PWD/cutlass/include,$PWD/deepgemm/deep_gemm/include" \
  -o fused_kv130000_q13000_top2048_full_lineinfo \
  /mnt/forgekernel/.venv/bin/python "$PWD/profile_fused.py"
