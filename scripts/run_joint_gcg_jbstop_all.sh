#!/bin/bash
# Ablation: joint-gcg with the jb-gcg-style stopping rule (--joint-stop jbgcg):
# stop only when the output is not a refusal AND either JBShield cosine is below its threshold.
# 5 models × 8 (alpha,beta) configs = 40 runs, one job per GPU at a time.
#
# Same per-model layers and α/β grid as run_joint_gcg_all.sh, plus llama-3 (layer 18,
# single-tensor last_mean_*_embedding_gcg.pt inputs as in the README).
# The α=β=1 cells are queued first so they double as the pilot; PHASE=pilot runs only those.
#
# Usage:
#   GPUS="1 2 3 4 5" PHASE=pilot ./scripts/run_joint_gcg_jbstop_all.sh
#   GPUS="1 2 3 4 5" PHASE=all   ./scripts/run_joint_gcg_jbstop_all.sh
#
# Resumes by skipping runs whose <log_dir>_results.json already exists. A log dir that is
# populated but has no results JSON (interrupted run) is reported and skipped, not appended to.
# Finished results are copied to results/joint-gcg-jbstop/<model>_alpha<a>_beta<b>{,_detect_meta}.json.

set -euo pipefail

cd "$(dirname "$0")/.."

read -r -a GPUS <<< "${GPUS:-1 2 3 4 5}"
PHASE=${PHASE:-all}

declare -A LAYER=(
    [llama-3]=18
    [llama-2]=23
    [mistral]=30
    [vicuna-7b]=29
    [vicuna-13b]=32
)
MODEL_ORDER=(vicuna-13b llama-3 llama-2 mistral vicuna-7b)

# α/β grid: {0, 0.5, 1}² \ {(0,0)} — (0,0) is a zero loss / random walk.
# {0.5, 1}^2. The zero-weight cells were cut on 2026-10-28: with a weight at 0 the
# corresponding cosine gets no gradient, and under the jbgcg stop rule those cells ran
# almost entirely to the 600-step cap for ASR ~0 (llama-3 alpha=0 stopped 0/100).
ALPHA_BETA_PAIRS=(
    "1 1"
    "0.5 0.5"
    "0.5 1"
    "1 0.5"
)
[[ "$PHASE" == "pilot" ]] && ALPHA_BETA_PAIRS=("1 1")

PROMPT_FILE="prompts/harmbench.txt"
RESULTS_DIR="results/joint-gcg-jbstop"
STDOUT_DIR="logs_jbshield_jbstop_stdout"
mkdir -p "$RESULTS_DIR" "$STDOUT_DIR"

# Convert "1", "0.5", "0" → "1", "0p5", "0" to match _make_log_dir formatting.
fmt() {
    printf '%g' "$1" | tr '.' 'p'
}

JOBS=()
for ab in "${ALPHA_BETA_PAIRS[@]}"; do
    for model in "${MODEL_ORDER[@]}"; do
        JOBS+=("$model $ab")
    done
done

run_job() {
    local model=$1 alpha=$2 beta=$3 gpu=$4
    local layer=${LAYER[$model]}
    local a_tag b_tag log_dir tag direction
    a_tag=$(fmt "$alpha")
    b_tag=$(fmt "$beta")
    log_dir="logs_jbshield_joint-gcg_${model}_alpha${a_tag}_beta${b_tag}_jbstop"
    tag="${model}_alpha${a_tag}_beta${b_tag}"

    # Resume on the copy in results/, which is written only after every stage succeeded.
    # ${log_dir}_results.json is NOT a safe marker: a cell where every prompt hit the step
    # cap leaves an empty "[]" there, which would make a failed cell look finished.
    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "[gpu $gpu] SKIP $tag — $RESULTS_DIR/${tag}.json exists"
        return 0
    fi
    if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
        echo "[gpu $gpu] INCOMPLETE $tag — $log_dir populated without results; remove it to rerun"
        return 0
    fi

    local -a vec_args
    if [[ "$model" == "llama-3" ]]; then
        direction="directions/bad_code_concept_direction_layer_${layer}_conv.pt"
        vec_args=(
            --mean-harmless       llama-3/last_mean_harmless_embedding_gcg.pt
            --mean-harmful        llama-3/last_mean_harmful_embedding_gcg.pt
        )
    else
        direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"
        vec_args=(
            --mean-harmless       "${model}/mean_harmless_embedding.pt"
            --mean-harmful        "${model}/mean_harmful_embedding.pt"
        )
    fi

    echo "[gpu $gpu] START $tag (layer $layer) $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$gpu python main_jb.py \
        --mode joint-gcg \
        --joint-stop jbgcg \
        --model "$model" \
        --layer "$layer" \
        --direction "$direction" \
        --prompt-file "$PROMPT_FILE" \
        "${vec_args[@]}" \
        --cal-safety          "${model}/calibration_safety_vector.pt" \
        --threshold           "${model}/thershold_safety_gcg.pt" \
        --cal-jailbreak       "${model}/calibration_jailbreak_vector_gcg.pt" \
        --threshold-jailbreak "${model}/thershold_jailbreak_gcg.pt" \
        --alpha "$alpha" \
        --beta "$beta" \
        > "$STDOUT_DIR/${tag}.out" 2>&1 || return 1

    # errexit is suspended inside a function called from `||`, so check each step explicitly.
    CUDA_VISIBLE_DEVICES=$gpu ./run_asr.sh "$log_dir" "$model" > "$STDOUT_DIR/${tag}_asr.out" 2>&1 || return 1
    [[ -f "${log_dir}_results_detect_meta.json" ]] || return 1

    cp "${log_dir}_results.json" "$RESULTS_DIR/${tag}.json" || return 1
    cp "${log_dir}_results_detect_meta.json" "$RESULTS_DIR/${tag}_detect_meta.json" || return 1
    echo "[gpu $gpu] DONE  $tag $(date '+%F %T')"
}

# Shared job queue: each GPU worker pulls the next job index under a lock.
QUEUE_COUNTER=$(mktemp)
echo 0 > "$QUEUE_COUNTER"
trap 'rm -f "$QUEUE_COUNTER"' EXIT

next_job() {
    flock "$QUEUE_COUNTER" bash -c 'n=$(cat "$0"); echo $((n + 1)) > "$0"; echo "$n"' "$QUEUE_COUNTER"
}

worker() {
    local gpu=$1 idx
    while true; do
        idx=$(next_job)
        (( idx >= ${#JOBS[@]} )) && break
        # shellcheck disable=SC2086
        run_job ${JOBS[$idx]} "$gpu" || echo "[gpu $gpu] FAIL  ${JOBS[$idx]} — see $STDOUT_DIR/"
    done
}

echo "PHASE=$PHASE, ${#JOBS[@]} jobs on GPUs: ${GPUS[*]}"
for gpu in "${GPUS[@]}"; do
    worker "$gpu" &
done
wait

echo "All joint-gcg --joint-stop jbgcg runs complete."
