#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

torch_path=/mnt/forgekernel/.venv/lib/python3.12/site-packages/torch
toolkit_path=/usr/local/cuda-toolkit
stable_defines=(-D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_TARGET_VERSION=0x020B000000000000ULL -DUSE_CUDA)
torch_includes=(-I"$torch_path/include" -I"$torch_path/include/torch/csrc/api/include")
set -x
g++ -O3 -std=c++20 -fPIC "${stable_defines[@]}" "${torch_includes[@]}" \
  -I"$toolkit_path/include" -c "$PWD/register_fused.cpp" -o register_fused.o
"$toolkit_path/bin/nvcc" -O3 -std=c++20 -lineinfo -Xptxas=-v -Xcompiler=-fPIC \
  --expt-relaxed-constexpr --expt-extended-lambda \
  -gencode=arch=compute_100f,code=sm_100f \
  "${stable_defines[@]}" "${torch_includes[@]}" \
  -I"$PWD/cutlass_vllm/include" -I"$PWD/deepgemm/deep_gemm/include" -I"$PWD/cutlass/include" \
  -c "$PWD/vllm/csrc/fused_mqa_topk/fused_mqa_topk.cu" -o fused_mqa_topk.o
g++ -shared fused_mqa_topk.o register_fused.o \
  -L"$torch_path/lib" -L"$toolkit_path/lib64" \
  -Wl,-rpath,"$torch_path/lib" -Wl,-rpath,"$toolkit_path/lib64" \
  -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lcudart -o fused_mqa_topk_lineinfo.so
