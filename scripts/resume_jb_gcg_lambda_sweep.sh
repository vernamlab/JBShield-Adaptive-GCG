#!/bin/bash
# Resume the Phase 2 jb-gcg lambda2 sweep after an interruption (e.g. the 08:50 auto-kill).
#
# The sweep script skips any cell whose results JSON exists, but a cell that was mid-attack
# when killed leaves a POPULATED log dir with no results -- the guard would mark that
# INCOMPLETE and skip it forever. jb-gcg has no mid-attack checkpoint, so such a cell must
# restart from prompt 1. This removes those partial _s<seed> log dirs, then relaunches the
# sweep: completed cells are skipped, interrupted cells rerun from scratch.
#
# Usage:  GPUS="0 1 2 3 4 5 6 7" SEED=0 ./scripts/resume_jb_gcg_lambda_sweep.sh

set -euo pipefail
cd "$(dirname "$0")/.."

SEED=${SEED:-0}
RESULTS_DIR="results/jb-gcg-lambda"

echo "=== resume: clearing partial (populated, no-result) _s${SEED} log dirs ==="
shopt -s nullglob
for d in logs_jbshield_jb-gcg_*_l1_2_l2_*_s${SEED}; do
    [[ -d "$d" ]] || continue
    # tag = the dir name minus the logs_jbshield_jb-gcg_ prefix, mapped to the results name.
    # results file: <model>_l1_2_l2_<v>_s<seed>.json. Derive it from the log-dir name.
    base="${d#logs_jbshield_jb-gcg_}"          # <model>_layer<L>_dir<L>_conv_l1_2_l2_<v>_s<seed>
    model="${base%%_layer*}"
    l2part="${base##*_l1_2_l2_}"               # <v>_s<seed>
    tag="${model}_l1_2_l2_${l2part}"
    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "  keep    $d (results exist)"
    else
        echo "  REMOVE  $d (no results -> will rerun)"
        rm -rf "$d"
    fi
done
shopt -u nullglob

echo "=== relaunching sweep (completed cells auto-skip) ==="
GPUS="${GPUS:-0 1 2 3 4 5 6 7}" SEED="$SEED" exec ./scripts/run_jb_gcg_lambda_sweep.sh
