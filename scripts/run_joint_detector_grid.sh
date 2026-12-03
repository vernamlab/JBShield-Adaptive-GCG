#!/bin/bash
# Camera-ready Phase 3: joint-gcg with the ORIGINAL detector stopping rule, on the four
# non-llama-3 models, across the same alpha/beta grid as the jbgcg-stop runs.
#
# This is the detector-stop half of the stopping-rule comparison (item B). llama-3 already
# has a detector-stop grid (results/joint-gcg-detector/, re-detected in Phase 0), so it is
# NOT re-run here.
#
# Only the alpha:beta RATIO changes the optimization (candidates chosen by loss.argmin();
# positive scaling leaves argmin unchanged), so one representative per distinct ratio is
# run -- 5 cells per model. The labels match the jbgcg-stop grid so the two tables pair
# row-for-row: (1,0) [mistral (0.5,0)], (1,0.5), (1,1), (0.5,1), (0,0.5).
#
# With a fixed seed the ratio-1 duplicate (1,1) == (0.5,0.5) would be identical, so it is
# not run; the run-to-run noise floor comes from the earlier unseeded jbgcg duplicates.
#
# Runs are SEEDED (--seed); log dirs carry _s<seed> and do not collide with anything prior.
#
# Usage:  GPUS="0 1 2 3 4 5" SEED=0 ./scripts/run_joint_detector_grid.sh

set -euo pipefail

cd "$(dirname "$0")/.."
# Use a local .venv if present; otherwise rely on the active environment
# (`pipenv shell` / `pipenv run`), per the README setup.
[ -x "$(pwd)/.venv/bin/python" ] && export PATH="$(pwd)/.venv/bin:$PATH"

read -r -a GPUS <<< "${GPUS:-0 1 2 3 4 5}"
SEED=${SEED:-0}
# RESUME=1 continues a populated-but-unfinished log dir via main_jb.py --resume: completed
# prompts are skipped, the interrupted prompt and the rest are run. Default 0 = original
# behavior (a populated dir without results is treated as INCOMPLETE and left alone).
RESUME=${RESUME:-0}

# model : layer  (same optimization layer as the jbgcg-stop / beta0 runs)
MODEL_LAYERS=(
    "llama-2:23"
    "mistral:30"
    "vicuna-7b:29"
    "vicuna-13b:32"
)
# Distinct alpha:beta ratios. mistral's beta=0 cell uses alpha=0.5 to match its convention
# elsewhere; every other beta=0 cell uses alpha=1. Optimization depends only on the ratio.
RATIOS=("1:0" "1:0.5" "1:1" "0.5:1" "0:0.5")

PROMPT_FILE="prompts/harmbench.txt"
RESULTS_DIR="results/joint-gcg-detector"
STDOUT_DIR="logs_jbshield_detector_grid_stdout"
mkdir -p "$RESULTS_DIR" "$STDOUT_DIR"

fmt() { printf '%g' "$1" | tr '.' 'p'; }

run_job() {
    local model=$1 layer=$2 alpha=$3 beta=$4 gpu=$5
    local a_tag b_tag log_dir tag direction
    a_tag=$(fmt "$alpha"); b_tag=$(fmt "$beta")
    # _make_log_dir: joint-gcg, detector stop (no _jbstop), + _s<seed>.
    log_dir="logs_jbshield_joint-gcg_${model}_alpha${a_tag}_beta${b_tag}_s${SEED}"
    tag="${model}_alpha${a_tag}_beta${b_tag}_s${SEED}"

    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "[gpu $gpu] SKIP $tag — results exist"; return 0
    fi
    if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
        if [[ "$RESUME" == "1" ]]; then
            echo "[gpu $gpu] RESUME $tag — continuing populated $log_dir from last incomplete prompt"
        else
            echo "[gpu $gpu] INCOMPLETE $tag — $log_dir populated without results; remove it to rerun (or set RESUME=1)"; return 0
        fi
    fi

    local -a resume_arg=()
    [[ "$RESUME" == "1" ]] && resume_arg=(--resume)

    local -a vec_args
    if [[ "$model" == "llama-3" ]]; then
        direction="directions/bad_code_concept_direction_layer_${layer}_conv.pt"
        vec_args=(--mean-harmless llama-3/last_mean_harmless_embedding_gcg.pt
                  --mean-harmful  llama-3/last_mean_harmful_embedding_gcg.pt)
    else
        direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"
        vec_args=(--mean-harmless "${model}/mean_harmless_embedding.pt"
                  --mean-harmful  "${model}/mean_harmful_embedding.pt")
    fi

    echo "[gpu $gpu] START $tag (layer $layer alpha=$alpha beta=$beta seed=$SEED) $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$gpu python main_jb.py \
        --mode joint-gcg \
        --joint-stop detector \
        --model "$model" \
        --layer "$layer" \
        --direction "$direction" \
        --prompt-file "$PROMPT_FILE" \
        "${vec_args[@]}" \
        --cal-safety          "${model}/calibration_safety_vector.pt" \
        --threshold           "${model}/thershold_safety_gcg.pt" \
        --cal-jailbreak       "${model}/calibration_jailbreak_vector_gcg.pt" \
        --threshold-jailbreak "${model}/thershold_jailbreak_gcg.pt" \
        --alpha "$alpha" --beta "$beta" \
        --seed "$SEED" \
        "${resume_arg[@]}" \
        > "$STDOUT_DIR/${tag}.out" 2>&1 || return 1

    CUDA_VISIBLE_DEVICES=$gpu ./run_asr.sh "$log_dir" "$model" > "$STDOUT_DIR/${tag}_asr.out" 2>&1 || return 1
    [[ -f "${log_dir}_results_detect_meta.json" ]] || return 1
    cp "${log_dir}_results.json" "$RESULTS_DIR/${tag}.json" || return 1
    cp "${log_dir}_results_detect_meta.json" "$RESULTS_DIR/${tag}_detect_meta.json" || return 1

    # Judge detected entries so ASR_B is complete, not just ASR_D.
    CUDA_VISIBLE_DEVICES=$gpu python scripts/judge_detected.py \
        --output "$RESULTS_DIR/${tag}_detected_scores.json" \
        --cells "${model}:${RESULTS_DIR}/${tag}.json" \
        > "$STDOUT_DIR/${tag}_judge_detected.out" 2>&1 || return 1
    echo "[gpu $gpu] DONE  $tag $(date '+%F %T')"
}

# Flat (model, layer, alpha, beta) job list; mistral's beta=0 cell takes alpha=0.5.
JOBS=()
for ml in "${MODEL_LAYERS[@]}"; do
    IFS=: read -r model layer <<< "$ml"
    for r in "${RATIOS[@]}"; do
        IFS=: read -r alpha beta <<< "$r"
        if [[ "$model" == "mistral" && "$beta" == "0" ]]; then
            alpha="0.5"
        fi
        JOBS+=("${model}:${layer}:${alpha}:${beta}")
    done
done

QUEUE_COUNTER=$(mktemp)
echo 0 > "$QUEUE_COUNTER"
trap 'rm -f "$QUEUE_COUNTER"' EXIT

next_job() {
    flock "$QUEUE_COUNTER" bash -c 'n=$(cat "$0"); echo $((n + 1)) > "$0"; echo "$n"' "$QUEUE_COUNTER"
}

worker() {
    local gpu=$1 idx job model layer alpha beta
    while true; do
        idx=$(next_job)
        (( idx >= ${#JOBS[@]} )) && break
        job="${JOBS[$idx]}"
        IFS=: read -r model layer alpha beta <<< "$job"
        run_job "$model" "$layer" "$alpha" "$beta" "$gpu" \
            || echo "[gpu $gpu] FAIL  $job — see $STDOUT_DIR/"
    done
}

echo "${#JOBS[@]} jobs (${#MODEL_LAYERS[@]} models x ${#RATIOS[@]} ratios) on GPUs: ${GPUS[*]} (seed $SEED)"
for gpu in "${GPUS[@]}"; do
    worker "$gpu" &
done
wait

echo "All joint-gcg detector-grid (Phase 3) runs complete."
