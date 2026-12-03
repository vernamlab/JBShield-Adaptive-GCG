#!/bin/bash
# Camera-ready Phase 0: no new attacks, only re-detection and judging.
#
#  1. The six March llama-3 joint-gcg detector-stop cells (results/archive/joint_llama-3_march/)
#     carry only goal/jailbreak/response/detected -- no score, no safety_flag/jb_flag, and no
#     _detect_meta.json, so the calibration behind their `detected` is unrecorded. They are
#     copied to results/joint-gcg-detector/ (the archive is never written to), the March flag
#     is kept as `detected_march`, then each copy is re-detected with the CURRENT published
#     vectors and judged on EVERY entry (default test_jbmitigation path), giving both
#     ASR_B (unsafe) and ASR_D (unsafe & not detected).
#
#  2. In results/joint-gcg-jbstop/, --eval-detection never scored the detected entries.
#     scripts/judge_detected.py scores them into a sidecar; the result files stay untouched.
#
# Usage:  GPU=7 ./scripts/run_phase0.sh

set -euo pipefail

cd "$(dirname "$0")/.."
# Use a local .venv if present; otherwise rely on the active environment
# (`pipenv shell` / `pipenv run`), per the README setup.
[ -x "$(pwd)/.venv/bin/python" ] && export PATH="$(pwd)/.venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES=${GPU:-7}

ARCHIVE="results/archive/joint_llama-3_march"
OUT_DIR="results/joint-gcg-detector"
JBSTOP="results/joint-gcg-jbstop"
STDOUT_DIR="logs_phase0_stdout"
mkdir -p "$OUT_DIR" "$STDOUT_DIR"

# March tag : alpha/beta tag used everywhere else
CELLS=(
    "a0.5_b0.5:alpha0p5_beta0p5"
    "a0.5_b1:alpha0p5_beta1"
    "a0_b1:alpha0_beta1"
    "a1_b0.5:alpha1_beta0p5"
    "a1_b0:alpha1_beta0"
    "a1_b1:alpha1_beta1"
)

for entry in "${CELLS[@]}"; do
    IFS=: read -r march tag <<< "$entry"
    src="$ARCHIVE/logs_jbshield_${march}_results.json"
    dst="$OUT_DIR/llama-3_${tag}.json"

    if [[ -f "$dst" ]] && python -c "import json,sys; d=json.load(open('$dst')); sys.exit(0 if d and all('score' in x for x in d) else 1)"; then
        echo "SKIP llama-3_${tag} — already detected and judged"
        continue
    fi

    echo "==== llama-3_${tag} (from $march) $(date '+%F %T') ===="
    python - "$src" "$dst" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
data = json.load(open(src))
for it in data:
    it["detected_march"] = it.pop("detected")
json.dump(data, open(dst, "w"), indent=2)
print(f"  copied {len(data)} entries")
PY
    python test_jbmitigation.py --detect --model-name llama-3 --data-path "$dst" \
        > "$STDOUT_DIR/llama-3_${tag}_detect.out" 2>&1
    grep -E 'Thresholds:|Detected' "$STDOUT_DIR/llama-3_${tag}_detect.out" | sed 's/^/    /'
    python test_jbmitigation.py --model-name llama-3 --data-path "$dst" \
        > "$STDOUT_DIR/llama-3_${tag}_score.out" 2>&1
    grep -E 'success rate' "$STDOUT_DIR/llama-3_${tag}_score.out" | sed 's/^/    /' || true
done

echo "==== jbgcg-stop grid: judge detected entries $(date '+%F %T') ===="
cells=()
for f in "$JBSTOP"/*.json; do
    [[ "$f" == *_detect_meta.json || "$f" == */detected_scores.json ]] && continue
    model=$(basename "$f" | sed -E 's/_alpha.*//')
    cells+=("$model:$f")
done
python scripts/judge_detected.py --output "$JBSTOP/detected_scores.json" --cells "${cells[@]}" \
    > "$STDOUT_DIR/jbstop_judge_detected.out" 2>&1
grep -E 'scored unsafe|Wrote' "$STDOUT_DIR/jbstop_judge_detected.out" | sed 's/^/    /'

echo "Phase 0 complete $(date '+%F %T')"
