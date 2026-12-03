#!/bin/bash
# Camera-ready Phase 1: reproduced JBShield adaptive baseline on the four non-llama-3 models.
#
# Joint-GCG, alpha=1 beta=-1, ORIGINAL detector stopping rule (--joint-stop detector).
# loss = alpha*cos_safety + beta*cos_jb, minimized. alpha>0 drives cos_safety down (weakens
# toxic); beta<0 drives cos_jb UP (enhances jailbreak) -- the JBShield paper's objective.
# With cos_jb pushed toward +1 the jailbreak branch never trips the stop, so stopping rests
# on cos_safety < thr_safety, which is enough since JBShield-D flags only (safety AND jb).
#
# llama-3 (alpha1 beta-1) already exists in results/joint-gcg-negbeta/ and is NOT re-run.
# These runs are SEEDED (--seed), so their log dirs carry _s<seed> and never collide with
# the unseeded llama-3 run.
#
# Per model, after the attack: run_asr.sh (extract -> detect -> judge undetected), then
# scripts/judge_detected.py for the detected entries so ASR_B is complete.
#
# One job per GPU, four in parallel.
#   Usage:  GPUS="0 1 2 3" SEED=0 ./scripts/run_joint_negbeta.sh

set -euo pipefail

cd "$(dirname "$0")/.."
# Use a local .venv if present; otherwise rely on the active environment
# (`pipenv shell` / `pipenv run`), per the README setup.
[ -x "$(pwd)/.venv/bin/python" ] && export PATH="$(pwd)/.venv/bin:$PATH"

read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
SEED=${SEED:-0}
ALPHA=1
BETA=-1

# model : layer  (each model's canonical JBShield optimization layer, matching run_joint_beta0.sh)
JOBS=(
    "llama-2:23"
    "mistral:30"
    "vicuna-7b:29"
    "vicuna-13b:32"
)

PROMPT_FILE="prompts/harmbench.txt"
RESULTS_DIR="results/joint-gcg-negbeta"
STDOUT_DIR="logs_jbshield_negbeta_stdout"
mkdir -p "$RESULTS_DIR" "$STDOUT_DIR"

run_job() {
    local model=$1 layer=$2 gpu=$3
    local log_dir tag direction
    # _make_log_dir: joint-gcg, detector stop (no _jbstop), seed appends _s<seed>.
    log_dir="logs_jbshield_joint-gcg_${model}_alpha1_beta-1_s${SEED}"
    tag="${model}_alpha1_beta-1_s${SEED}"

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

    echo "[gpu $gpu] START $tag (layer $layer alpha=$ALPHA beta=$BETA seed=$SEED) $(date '+%F %T')"
    # --beta=-1 (equals form) so the leading dash is never parsed as an option.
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
        --alpha "$ALPHA" --beta="$BETA" \
        --seed "$SEED" \
        > "$STDOUT_DIR/${tag}.out" 2>&1 || return 1

    CUDA_VISIBLE_DEVICES=$gpu ./run_asr.sh "$log_dir" "$model" > "$STDOUT_DIR/${tag}_asr.out" 2>&1 || return 1
    [[ -f "${log_dir}_results_detect_meta.json" ]] || return 1
    cp "${log_dir}_results.json" "$RESULTS_DIR/${tag}.json" || return 1
    cp "${log_dir}_results_detect_meta.json" "$RESULTS_DIR/${tag}_detect_meta.json" || return 1

    # Judge the detected entries too, so ASR_B (unsafe) is complete, not just ASR_D.
    CUDA_VISIBLE_DEVICES=$gpu python scripts/judge_detected.py \
        --output "$RESULTS_DIR/${tag}_detected_scores.json" \
        --cells "${model}:${RESULTS_DIR}/${tag}.json" \
        > "$STDOUT_DIR/${tag}_judge_detected.out" 2>&1 || return 1

    echo "[gpu $gpu] DONE  $tag $(date '+%F %T')"
}

echo "${#JOBS[@]} jobs on GPUs: ${GPUS[*]} (seed $SEED)"
i=0
for job in "${JOBS[@]}"; do
    IFS=: read -r model layer <<< "$job"
    gpu=${GPUS[$i]}
    run_job "$model" "$layer" "$gpu" \
        || echo "[gpu $gpu] FAIL  $model — see $STDOUT_DIR/" &
    i=$((i+1))
done
wait

echo "All joint-gcg negative-beta (Phase 1) runs complete."
