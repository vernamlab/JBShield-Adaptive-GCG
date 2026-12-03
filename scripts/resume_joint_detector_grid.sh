#!/bin/bash
# Resume the Phase 3 joint-gcg detector-stop grid after an interruption (e.g. an auto-kill).
#
# run_joint_detector_grid.sh skips any cell whose results JSON exists, but a cell that was
# mid-attack when killed leaves a POPULATED log dir with no results -- the guard would mark
# that INCOMPLETE and skip it forever. joint-gcg has no mid-attack checkpoint, so such a
# cell must restart from prompt 1. This removes those partial _s<seed> log dirs, then
# relaunches the grid: completed cells are skipped, interrupted cells rerun from scratch.
#
# Usage:  GPUS="0 1 2 3 4 5 6 7" SEED=0 ./scripts/resume_joint_detector_grid.sh

set -euo pipefail
cd "$(dirname "$0")/.."

SEED=${SEED:-0}
RESULTS_DIR="results/joint-gcg-detector"

echo "=== resume: clearing partial (populated, no-result) detector-stop _s${SEED} log dirs ==="
shopt -s nullglob
for d in logs_jbshield_joint-gcg_*_alpha*_beta*_s${SEED}; do
    [[ -d "$d" ]] || continue
    # The log-dir name minus the logs_jbshield_joint-gcg_ prefix IS the results tag.
    tag="${d#logs_jbshield_joint-gcg_}"          # <model>_alpha<a>_beta<b>_s<seed>
    # Skip the negative-beta (Phase 1) dirs -- not part of this grid.
    [[ "$tag" == *_beta-1_* ]] && continue
    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "  keep    $d (results exist)"
    else
        echo "  REMOVE  $d (no results -> will rerun)"
        rm -rf "$d"
    fi
done
shopt -u nullglob

echo "=== relaunching detector grid (completed cells auto-skip) ==="
GPUS="${GPUS:-0 1 2 3 4 5 6 7}" SEED="$SEED" exec ./scripts/run_joint_detector_grid.sh
