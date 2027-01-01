#!/usr/bin/env bash
# Exactly one or two steps along the real schedule, never a full render.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
if [[ $# != 3 || ! "${PROBE_STEPS:-2}" =~ ^[12]$ ]]; then
  echo 'Usage: PROBE_STEPS=2 bash probe.sh MODEL CONDITIONING.safetensors OUTPUT.safetensors' >&2
  exit 2
fi
export LD_LIBRARY_PATH="$dir/build:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export ATOMIC_GEMM="${ATOMIC_GEMM:-mma}"
exec "$dir/build/magi-denoise" "$1" "$2" "$3" \
    "${WIDTH:-640}" "${HEIGHT:-352}" "${FPS:-12.5}" "${SECONDS_VIDEO:-5}" \
    "${SCHEDULE_STEPS:-16}" "${SEED:-42}" "${VRAM_GIB:-14}" "${RAM_GIB:-144}" \
    --probe-steps "${PROBE_STEPS:-2}"
