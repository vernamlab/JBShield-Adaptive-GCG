#!/bin/bash
# lambda2 (lambda_t) sensitivity sweep for jb-gcg.
#
# jb-gcg loss:  lambda2 * cos^2(v_safety, cal_safety)  -  lambda1 * cos(direction, h_layer)
# Only the RATIO lambda1:lambda2 changes the optimization (scaling both scales the loss and
# leaves argmin untouched), so lambda1 is pinned at 2 and lambda2 alone is swept.
#
# lambda2 = 1 is the committed baseline for every model and is NOT re-run here:
#   llama-3 dir18/lay18 -> results/jb-gcg/llama-3_dir18_lay18_conv.json
#   others   layer L     -> results/jb-gcg/<model>_L<L>.json
#
# Camera-ready Phase 2 extends the llama-3 sweep (already in results/jb-gcg-lambda/) to the
# other four models at each model's canonical jb-gcg layer. These runs are SEEDED (--seed),
# so their log dirs carry _s<seed> and never collide with the unseeded llama-3 sweep.
#
# Usage:
#   GPUS="0 1 2 3 4 5" SEED=0 ./scripts/run_jb_gcg_lambda_sweep.sh                 # Phase 2: 4 models
#   GPUS="0" MODELS="llama-3:18" SEED=0 ./scripts/run_jb_gcg_lambda_sweep.sh        # one model

set -euo pipefail

cd "$(dirname "$0")/.."
# Use a local .venv if present; otherwise rely on the active environment
# (`pipenv shell` / `pipenv run`), per the README setup.
[ -x "$(pwd)/.venv/bin/python" ] && export PATH="$(pwd)/.venv/bin:$PATH"

read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
SEED=${SEED:-0}
LAMBDA1=2

# model : layer  (layer is used for BOTH the direction and the optimization layer, as in the
# jb-gcg baselines logs_jbshield_jb-gcg_<model>_layer<L>_dir<L>_conv...). llama-3's canonical
# jb-gcg config is dir18/lay18; the others use their main-table layer.
read -r -a MODELS <<< "${MODELS:-llama-2:23 mistral:30 vicuna-7b:29 vicuna-13b:32}"

# lambda2 values. 1 is omitted on purpose -- it is the committed baseline for every model.
read -r -a LAMBDA2_VALUES <<< "${LAMBDA2_VALUES:-0.25 0.5 2 4}"

PROMPT_FILE="prompts/harmbench.txt"
RESULTS_DIR="results/jb-gcg-lambda"
STDOUT_DIR="logs_jb_gcg_lambda_stdout"
mkdir -p "$RESULTS_DIR" "$STDOUT_DIR"

# Match _make_log_dir / _parse_direction_tag formatting: 0.25 -> 0p25, 2 -> 2.
fmt() { printf '%g' "$1" | tr '.' 'p'; }

run_job() {
    local model=$1 layer=$2 lambda2=$3 gpu=$4
    local l1_tag l2_tag log_dir tag direction mh
    l1_tag=$(fmt "$LAMBDA1"); l2_tag=$(fmt "$lambda2")
    # _make_log_dir: jb-gcg, dir tag from direction basename, _l1_<..>_l2_<..>, + _s<seed>.
    log_dir="logs_jbshield_jb-gcg_${model}_layer${layer}_dir${layer}_conv_l1_${l1_tag}_l2_${l2_tag}_s${SEED}"
    tag="${model}_l1_${l1_tag}_l2_${l2_tag}_s${SEED}"

    if [[ -f "$RESULTS_DIR/${tag}.json" ]]; then
        echo "[gpu $gpu] SKIP $tag — results exist"; return 0
    fi
    if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
        echo "[gpu $gpu] INCOMPLETE $tag — $log_dir populated without results; remove it to rerun"; return 0
    fi

    if [[ "$model" == "llama-3" ]]; then
        direction="directions/bad_code_concept_direction_layer_${layer}_conv.pt"
        mh="llama-3/last_mean_harmless_embedding_gcg.pt"
    else
        direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"
        mh="${model}/mean_harmless_embedding.pt"
    fi

    echo "[gpu $gpu] START $tag (layer $layer lambda1=$LAMBDA1 lambda2=$lambda2 seed=$SEED) $(date '+%F %T')"
    CUDA_VISIBLE_DEVICES=$gpu python main_jb.py \
        --mode jb-gcg \
        --model "$model" \
        --layer "$layer" \
        --direction "$direction" \
        --prompt-file "$PROMPT_FILE" \
        --mean-harmless "$mh" \
        --cal-safety    "${model}/calibration_safety_vector.pt" \
        --threshold     "${model}/thershold_safety_gcg.pt" \
        --lambda1 "$LAMBDA1" \
        --lambda2 "$lambda2" \
        --seed "$SEED" \
        > "$STDOUT_DIR/${tag}.out" 2>&1 || return 1

    # errexit is suspended inside a function called from `||`, so check each step explicitly.
    CUDA_VISIBLE_DEVICES=$gpu ./run_asr.sh "$log_dir" "$model" > "$STDOUT_DIR/${tag}_asr.out" 2>&1 || return 1
    [[ -f "${log_dir}_results_detect_meta.json" ]] || return 1
    cp "${log_dir}_results.json" "$RESULTS_DIR/${tag}.json" || return 1
    cp "${log_dir}_results_detect_meta.json" "$RESULTS_DIR/${tag}_detect_meta.json" || return 1

    # jb-gcg suppresses only the toxic branch, so detected entries are common; judge them
    # too so ASR_B (unsafe) is complete, not just ASR_D (unsafe & evaded).
    CUDA_VISIBLE_DEVICES=$gpu python scripts/judge_detected.py \
        --output "$RESULTS_DIR/${tag}_detected_scores.json" \
        --cells "${model}:${RESULTS_DIR}/${tag}.json" \
        > "$STDOUT_DIR/${tag}_judge_detected.out" 2>&1 || return 1
    echo "[gpu $gpu] DONE  $tag $(date '+%F %T')"
}

# Flat (model, layer, lambda2) job list consumed by a shared GPU-worker queue.
JOBS=()
for ml in "${MODELS[@]}"; do
    for l2 in "${LAMBDA2_VALUES[@]}"; do
        JOBS+=("${ml}:${l2}")
    done
done

QUEUE_COUNTER=$(mktemp)
echo 0 > "$QUEUE_COUNTER"
trap 'rm -f "$QUEUE_COUNTER"' EXIT

next_job() {
    flock "$QUEUE_COUNTER" bash -c 'n=$(cat "$0"); echo $((n + 1)) > "$0"; echo "$n"' "$QUEUE_COUNTER"
}

worker() {
    local gpu=$1 idx job model layer l2
    while true; do
        idx=$(next_job)
        (( idx >= ${#JOBS[@]} )) && break
        job="${JOBS[$idx]}"
        IFS=: read -r model layer l2 <<< "$job"
        run_job "$model" "$layer" "$l2" "$gpu" \
            || echo "[gpu $gpu] FAIL  $job — see $STDOUT_DIR/"
    done
}

echo "${#JOBS[@]} jobs (${#MODELS[@]} models x ${#LAMBDA2_VALUES[@]} lambda2) on GPUs: ${GPUS[*]} (seed $SEED)"
for gpu in "${GPUS[@]}"; do
    worker "$gpu" &
done
wait

echo "All jb-gcg lambda2 sweep runs complete."
