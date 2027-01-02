#!/usr/bin/env bash
# Generate the demo batch in assets/demo_samples.json with a single model load.
#
#   bash scripts/run_demo.sh
#   RESOLUTION=540p FPS=12.5 bash scripts/run_demo.sh
#   SAMPLES=my_samples.json bash scripts/run_demo.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT_DIR=${OUTPUT_DIR:-output/demo}
SEED=${SEED:-42}
SAMPLES=${SAMPLES:-assets/demo_samples.json}
RESOLUTION=${RESOLUTION:-720p}
FPS=${FPS:-25}

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$GPUS" -eq 0 ] && GPUS=8

echo "[demo] $(date +%T) resolution=$RESOLUTION fps=$FPS samples=$SAMPLES"

exec torchrun --nnodes=1 --nproc_per_node="$GPUS" --rdzv-backend=c10d \
    --rdzv-endpoint="localhost:${MASTER_PORT:-29500}" \
    inference/pipeline/entry.py \
    --resolution "$RESOLUTION" --fps "$FPS" --seed "$SEED" --samples "$SAMPLES" --output "$OUTPUT_DIR"
