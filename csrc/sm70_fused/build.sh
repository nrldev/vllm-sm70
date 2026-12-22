#!/bin/sh
# Builds vllm/_sm70_fused_C.so against the installed torch, without the full CMake build.
# usage: PYTHON=.venv/bin/python CUDA_HOME=/usr/local/cuda-12.8 CXX=g++-13 csrc/sm70_fused/build.sh [output dir]
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python}
T=$($PYTHON -c 'import os, torch; print(os.path.dirname(torch.__file__))')
OUT=${1:-$HERE/../../vllm}
"${CUDA_HOME:?}/bin/nvcc" -ccbin "${CXX:-g++}" -std=c++17 -O3 -arch=sm_70 --shared -Xcompiler -fPIC -Wno-deprecated-gpu-targets \
  -I"$T/include" -I"$T/include/torch/csrc/api/include" "$HERE/grouped_experts.cu" "$HERE/q8_linear.cu" "$HERE/fused_lora.cu" "$HERE/host_rows.cu" "$HERE/gdn_state_i16.cu" -o "$OUT/_sm70_fused_C.so" \
  -L"$T/lib" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -Xlinker -rpath -Xlinker "$T/lib"
