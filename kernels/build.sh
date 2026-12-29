#!/bin/sh
# Builds the compiled parts again: kernels/build.sh [path of nvcc]. Only needed after a change of the sources here.
# Needs gcc and the CUDA toolkit 12.8 or newer (it must know the RTX 50 cards, sm_120). Everything else is compiled by PyTorch at run time.
set -e
cd "$(dirname "$0")"
NVCC=${1:-nvcc}
gcc -O2 -shared -fPIC -pthread reader.c -o ../engine/reader.so
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math -DSTAG attn.cu -o ../engine/attn.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 mix.cu -o ../engine/mix.cubin
python3 build_experts.py "$NVCC"
echo done
