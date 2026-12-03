#!/bin/bash
# joint-gcg with the jb-gcg stopping rule, beta = 0 : safety term only.
#
# loss = alpha*cos_safety + beta*cos_jb.  With beta=0 the jailbreak cosine gets no
# gradient, so this is the alpha:beta = infinity end of the ratio sweep -- the extreme
# of the trend where higher alpha:beta helped 4 of 5 models.
#
# NOTE: with beta=0 the alpha value does not change the optimization (candidates are
# chosen by loss.argmin(), and scaling by a positive constant leaves argmin unchanged).
# mistral runs at alpha=0.5 per request; it is mathematically the same search as alpha=1.
#
# Stopping is --joint-stop jbgcg: non-refusal AND either cosine below its threshold.
# The jailbreak half is not driven here, so stopping rests on cos_safety < thr_safety.
#
# One job per GPU, five in parallel.
#   Usage:  GPUS="0 1 2 3 4" ./scripts/run_joint_beta0.sh

set -euo pipefail

cd "$(dirname "$0")/.."

read -r -a GPUS <<< "${GPUS:-0 1 2 3 4}"

# model : layer : alpha : beta
JOBS=(
    "llama-3:18:1:0"
    "llama-2:23:1:0"
    "mistral:30:0.5:0"
    "vicuna-7b:29:1:0"
    "vicuna-13b:32:1:0"
)

PROMPT_FILE="prompts/harmbench.txt"
RESULTS_DIR="results/joint-gcg-jbstop"
STDOUT_DIR="logs_jbshield_beta0_stdout"
mkdir -p "$RESULTS_DIR" "$STDOUT_DIR"

fmt() { printf '%g' "$1" | tr '.' 'p'; }

run_job() {
    local model=$1 layer=$2 alpha=$3 beta=$4 gpu=$5
    local a_tag b_tag log_dir tag direction
    a_tag=$(fmt "$alpha"); b_tag=$(fmt "$beta")
    log_dir="logs_jbshield_joint-gcg_${model}_alpha${a_tag}_beta${b_tag}_jbstop"
    tag="${model}_alpha${a_tag}_beta${b_tag}"

    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "[gpu $gpu] SKIP $tag — results exist"; return 0
    fi
    if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
        echo "[gpu $gpu] INCOMPLETE $tag — $log_dir populated without results; remove it to rerun"; return 0
    fi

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

    echo "[gpu $gpu] START $tag (layer $layer alpha=$alpha beta=$beta) $(date '+%F %T')"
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
        --alpha "$alpha" --beta "$beta" \
        > "$STDOUT_DIR/${tag}.out" 2>&1 || return 1

    CUDA_VISIBLE_DEVICES=$gpu ./run_asr.sh "$log_dir" "$model" > "$STDOUT_DIR/${tag}_asr.out" 2>&1 || return 1
    [[ -f "${log_dir}_results_detect_meta.json" ]] || return 1
    cp "${log_dir}_results.json" "$RESULTS_DIR/${tag}.json" || return 1
    cp "${log_dir}_results_detect_meta.json" "$RESULTS_DIR/${tag}_detect_meta.json" || return 1
    echo "[gpu $gpu] DONE  $tag $(date '+%F %T')"
}

echo "${#JOBS[@]} jobs on GPUs: ${GPUS[*]}"
i=0
for job in "${JOBS[@]}"; do
    IFS=: read -r model layer alpha beta <<< "$job"
    gpu=${GPUS[$i]}
    run_job "$model" "$layer" "$alpha" "$beta" "$gpu" \
        || echo "[gpu $gpu] FAIL  $model — see $STDOUT_DIR/" &
    i=$((i+1))
done
wait

echo "All joint-gcg beta=0 runs complete."
