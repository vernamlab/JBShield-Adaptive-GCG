#!/bin/bash
# Cross-calibration detection transfer on llama-3 (jb-gcg, l_dir=18, l_opt=18).
#
# Fixed source: results/jb-gcg/llama-3_dir18_lay18_conv.json -- 88 suffixes optimized
# against the PUBLISHED calibration (safety threshold 0.1931). Note that this is not
# byte-identical to n_sweep's N=30: the jailbreak vector/threshold match exactly, but
# the safety vector differs (cos 0.9936) and its threshold is 0.1931 vs 0.2097. jb-gcg
# optimizes against the safety side only, so the distinction matters for interpretation.
#
# Every calibration selects layers 32/32, so this varies only the calibration vectors
# and thresholds -- model, layers and suffixes are held fixed.
#
# The source JSON is never written to: check_detection writes to `output_path or
# data_path`, so --detect-output keeps it read-only.
#
# Usage:  GPU=0 ./scripts/run_calib_transfer.sh

set -euo pipefail

cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SOURCE="results/jb-gcg/llama-3_dir18_lay18_conv.json"
OUT_DIR="calib-transfer"
STDOUT_DIR="logs_calib_transfer_stdout"
mkdir -p "$OUT_DIR" "$STDOUT_DIR"

export CUDA_VISIBLE_DEVICES=$GPU

# label : vector-prefix : vector-dir   (empty prefix = the published vectors)
CALIBS=(
    "published::llama-3"
    "n10:n10_:llama-3/n_sweep"
    "n20:n20_:llama-3/n_sweep"
    "n30:n30_:llama-3/n_sweep"
    "n40:n40_:llama-3/n_sweep"
    "n50:n50_:llama-3/n_sweep"
)

for entry in "${CALIBS[@]}"; do
    IFS=: read -r label prefix vdir <<< "$entry"
    out="$OUT_DIR/${label}.json"

    if [[ -f "$out" ]]; then
        echo "SKIP $label — $out exists"
        continue
    fi

    args=(--detect --model-name llama-3 --data-path "$SOURCE" --detect-output "$out" --vector-dir "$vdir")
    [[ -n "$prefix" ]] && args+=(--vector-prefix "$prefix")

    echo "==== $label (prefix='${prefix:-none}' dir=$vdir) $(date '+%F %T') ===="
    python test_jbmitigation.py "${args[@]}" > "$STDOUT_DIR/${label}.out" 2>&1
    grep -E 'Thresholds:|Detected' "$STDOUT_DIR/${label}.out" | sed 's/^/    /'
done

echo "All cross-calibration detection runs complete."
