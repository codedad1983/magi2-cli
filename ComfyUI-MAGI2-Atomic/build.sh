#!/usr/bin/env bash
# Build the two command-line programs in the same environment as ComfyUI.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
torch_root="$("$python_bin" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent)')"
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)")")}"
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
    echo "Install the CUDA development toolkit or set CUDA_HOME." >&2
    exit 1
fi
arch="${ATOMIC_ARCH:-120}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$((arch/10)).$((arch%10))}"
export LD_LIBRARY_PATH="$torch_root/lib:${LD_LIBRARY_PATH:-}"
for lib in "$torch_root"/../nvidia/*/lib; do
    [[ -d "$lib" ]] && export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
done
export LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH:${LIBRARY_PATH:-}"
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_PREFIX_PATH="$torch_root" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" "$@"
cmake --build build --parallel "${JOBS:-4}"
if ldd build/magi-denoise | grep 'not found'; then
    echo 'Missing runtime libraries. Check LD_LIBRARY_PATH and the selected Torch environment.' >&2
    exit 1
fi
