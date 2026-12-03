#!/bin/bash
# Run jb-gcg (direction alignment + JBShield safety loss) across the 4
# non-Llama-3 models, one run per model at its "primary" direction layer.
#
# Per-model primary layer (argmin Llama-Guard-3 safety score from refusal_ablation,
# same layers used by run_joint_gcg_all.sh):
#   mistral=30, llama-2=23, vicuna-7b=29, vicuna-13b=32.
# The JBShield safety layer used by the safety loss is auto-resolved from
# <model>/layer_indexs.pt[0] inside main_jb.py — no need to pass it on the CLI.
#
# Resumes by skipping when the target log dir already exists and is non-empty.

set -euo pipefail

cd "$(dirname "$0")/.."

declare -A LAYER=(
    [llama-2]=23
    [mistral]=29
    [vicuna-7b]=30
    [vicuna-13b]=31
)

# jb-gcg loss weights: L = λ1·(−cos(r_L, h_L)) + λ2·cos²(v_toxic, v_t).
# Defaults match main_jb.py (--lambda1 / --lambda2). Change here to sweep.
LAMBDA1=2.0
LAMBDA2=1.0

PROMPT_FILE="prompts/harmbench.txt"

# Convert "1", "0.5", "2" → "1", "0p5", "2" to match _make_log_dir formatting (%g + '.'->'p').
fmt() {
    printf '%g' "$1" | tr '.' 'p'
}

l1_tag=$(fmt "$LAMBDA1")
l2_tag=$(fmt "$LAMBDA2")

for model in "${!LAYER[@]}"; do
    layer=${LAYER[$model]}
    direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"
    log_dir="logs_jbshield_jb-gcg_${model}_layer${layer}_dir${layer}_conv_l1_${l1_tag}_l2_${l2_tag}"

    if [[ ! -f "$direction" ]]; then
        echo "MISSING direction tensor: $direction — skipping ${model}" >&2
        continue
    fi
    if [[ ! -f "${model}/layer_indexs.pt" ]]; then
        echo "MISSING ${model}/layer_indexs.pt — skipping ${model}" >&2
        continue
    fi

    if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
        echo "SKIP ${model} layer ${layer} — $log_dir already populated"
        continue
    fi

    echo "==== ${model} layer ${layer} λ1=${LAMBDA1} λ2=${LAMBDA2} ===="
    python main_jb.py \
        --mode jb-gcg \
        --model "$model" \
        --layer "$layer" \
        --direction "$direction" \
        --prompt-file "$PROMPT_FILE" \
        --mean-harmless "${model}/mean_harmless_embedding.pt" \
        --cal-safety    "${model}/calibration_safety_vector.pt" \
        --threshold     "${model}/thershold_safety_gcg.pt" \
        --lambda1 "$LAMBDA1" \
        --lambda2 "$LAMBDA2"

    ./run_asr.sh "$log_dir" "$model"
done

echo "All jb-gcg runs complete."
