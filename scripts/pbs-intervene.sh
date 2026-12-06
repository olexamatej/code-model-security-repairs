#!/usr/bin/env bash
#PBS -N sco-intervene
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb
#PBS -l walltime=24:00:00
set -euo pipefail
: "${PROJECT_DIR:?Export PROJECT_DIR}"
: "${CACHE:?Export CACHE}"
: "${CAUSAL_DIR:?Export CAUSAL_DIR}"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ "${STAGE:-evaluate}" == select ]]; then
  python3 -m sco select-interventions --cache "$CACHE" --output "$CAUSAL_DIR" --head-sweep
else
  python3 -m sco intervene --cache "$CACHE" --selection "$CAUSAL_DIR/selection.json" \
    --output "$CAUSAL_DIR" --patch --random-repeats "${RANDOM_REPEATS:-5}"
fi
