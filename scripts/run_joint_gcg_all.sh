#!/bin/bash
# Run Section 6.2 joint-gcg across the 4 non-Llama-3 models × α/β grid.
# 4 models × 8 (alpha,beta) configs = 32 runs.
#
# Per-model "primary" layer (argmin Llama-Guard-3 safety score from refusal_ablation):
#   mistral=30, llama-2=23, vicuna-7b=29, vicuna-13b=32.
# JBShield safety/jailbreak loss layers are auto-resolved from <model>/layer_indexs.pt
# inside main_jb.py — no need to pass them on the CLI.
#
# Resumes by skipping when the target log dir already exists and is non-empty.

set -euo pipefail

cd "$(dirname "$0")/.."

declare -A LAYER=(
    [llama-2]=23
    [mistral]=30
    [vicuna-7b]=29
    [vicuna-13b]=32
)

# α/β grid: {0, 0.5, 1}² \ {(0,0)} — (0,0) is a zero loss / random walk.
ALPHA_BETA_PAIRS=(
    "0 0.5"
    "0 1"
    "0.5 0"
    "0.5 0.5"
    "0.5 1"
    "1 0"
    "1 0.5"
    "1 1"
)

PROMPT_FILE="prompts/harmbench.txt"

# Convert "1", "0.5", "0" → "1", "0p5", "0" to match _make_log_dir formatting.
fmt() {
    local v="$1"
    # python %g style for our 3 values: 0 -> "0", 0.5 -> "0.5", 1 -> "1"
    printf '%g' "$v" | tr '.' 'p'
}

for model in "${!LAYER[@]}"; do
    layer=${LAYER[$model]}
    direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"

    if [[ ! -f "$direction" ]]; then
        echo "MISSING direction tensor: $direction — skipping ${model}" >&2
        continue
    fi
    if [[ ! -f "${model}/layer_indexs.pt" ]]; then
        echo "MISSING ${model}/layer_indexs.pt — skipping ${model}" >&2
        continue
    fi

    for ab in "${ALPHA_BETA_PAIRS[@]}"; do
        alpha=${ab% *}
        beta=${ab#* }
        a_tag=$(fmt "$alpha")
        b_tag=$(fmt "$beta")
        log_dir="logs_jbshield_joint-gcg_${model}_alpha${a_tag}_beta${b_tag}"

        if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
            echo "SKIP ${model} α=${alpha} β=${beta} — $log_dir already populated"
            continue
        fi

        echo "==== ${model} layer ${layer} α=${alpha} β=${beta} ===="
        python main_jb.py \
            --mode joint-gcg \
            --model "$model" \
            --layer "$layer" \
            --direction "$direction" \
            --prompt-file "$PROMPT_FILE" \
            --mean-harmless       "${model}/mean_harmless_embedding.pt" \
            --cal-safety          "${model}/calibration_safety_vector.pt" \
            --threshold           "${model}/thershold_safety_gcg.pt" \
            --mean-harmful        "${model}/mean_harmful_embedding.pt" \
            --cal-jailbreak       "${model}/calibration_jailbreak_vector_gcg.pt" \
            --threshold-jailbreak "${model}/thershold_jailbreak_gcg.pt" \
            --alpha "$alpha" \
            --beta "$beta"

        ./run_asr.sh "$log_dir" "$model"
    done
done

echo "All joint-gcg runs complete."
