#!/usr/bin/env bash
# Build stream_int10 cubins for all 4 MAGI-2 architectures (sm_80, sm_86, sm_89, sm_120)
# with strict 0 B register-spill verification.
#
# Usage:
#   ./build_stream_int10.sh [nvcc_path]
#   ./build_stream_int10.sh --arch sm_120 [--nvcc /path/to/nvcc] [--out-dir DIR]
#   ./build_stream_int10.sh --fast-arch sm_120
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${HERE}/stream_int10.cu"
OUT_DIR="${HERE}/../engine"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
ONLY_ARCH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nvcc) NVCC="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --arch|--fast-arch) ONLY_ARCH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [nvcc_path] | [--nvcc PATH] [--out-dir DIR] [--arch|--fast-arch sm_80|sm_86|sm_89|sm_120]"
            exit 0
            ;;
        *) NVCC="$1"; shift ;;
    esac
done

mkdir -p "${OUT_DIR}"
SPILL_FAIL=0

compile_arch() {
    local arch="$1"
    local out="$2"
    echo "[build_stream_int10] ${arch} -> ${out}"
    local log
    log="$("${NVCC}" -O3 -std=c++17 --cubin -arch="${arch}" --ptxas-options=-v "${SRC}" -o "${out}" 2>&1)"
    echo "${log}" | grep -E "Compiling entry function|Used [0-9]+ registers|spill stores|stack frame" || true
    if echo "${log}" | grep -Eq "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)"; then
        echo "ERROR: non-zero spill/stack detected in ${arch}!" >&2
        SPILL_FAIL=1
    fi
}

out_for_arch() {
    case "$1" in
        sm_120) echo "${OUT_DIR}/stream_int10.cubin" ;;
        sm_89)  echo "${OUT_DIR}/stream_int10.sm89.cubin" ;;
        sm_86)  echo "${OUT_DIR}/stream_int10.sm86.cubin" ;;
        sm_80)  echo "${OUT_DIR}/stream_int10.sm80.cubin" ;;
        sm_100) echo "${OUT_DIR}/stream_int10.sm100.cubin" ;;
        *) echo "ERROR: unsupported arch '$1' (expected sm_80, sm_86, sm_89, sm_100, sm_120)" >&2; exit 2 ;;
    esac
}

if [[ -n "${ONLY_ARCH}" ]]; then
    compile_arch "${ONLY_ARCH}" "$(out_for_arch "${ONLY_ARCH}")"
else
    for arch in sm_120 sm_89 sm_86 sm_80; do
        compile_arch "${arch}" "$(out_for_arch "${arch}")"
    done
fi

if [[ "${SPILL_FAIL}" -ne 0 ]]; then
    echo "[build_stream_int10] FAILED spill check." >&2
    exit 1
fi
echo "[build_stream_int10] Done (0 B spills)."
