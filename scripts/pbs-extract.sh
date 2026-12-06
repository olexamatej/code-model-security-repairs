#!/usr/bin/env bash
# Example only: adapt queue, GPU, memory and walltime to your MetaCentrum site.
#PBS -N sco-extract
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb
#PBS -l walltime=12:00:00
set -euo pipefail
: "${PROJECT_DIR:?Export PROJECT_DIR (repository path)}"
: "${SAMPLES:?Export SAMPLES (absolute JSONL path)}"
: "${CACHE:?Export CACHE (shared absolute output directory)}"
: "${CONFIG:?Export CONFIG (absolute model config path)}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Optional environment: source "$PROJECT_DIR/.venv/bin/activate"
# Use separate qsub jobs or a site-specific array, one index per shard.
python3 -m sco extract-activations --input "$SAMPLES" --output "$CACHE" --config "$CONFIG" \
  --shard-index "${SHARD_INDEX:-0}" --num-shards "${NUM_SHARDS:-1}"
