#!/bin/bash
# Run Section 6.1 dir-gcg across the 4 non-Llama-3 models × per-model layers.
# 16 runs total. Resumes from any previously-completed model+layer block by
# skipping when the corresponding log directory already exists and is non-empty.

set -euo pipefail

# Run from repo root regardless of where this script is invoked from.
cd "$(dirname "$0")/.."

declare -A LAYERS=(
    [llama-2]="23 24 25 26"
    [mistral]="12 29 30 31"
    [vicuna-7b]="28 29 30 31"
    [vicuna-13b]="31 32 33 34"
)

PROMPT_FILE="prompts/harmbench.txt"
PROMPT_TAG="harmbench"

for model in "${!LAYERS[@]}"; do
    for layer in ${LAYERS[$model]}; do
        direction="directions/${model}_bad_code_concept_direction_layer_${layer}_conv.pt"
        log_dir="logs_jbshield_dir-gcg_${model}_layer${layer}_dir${layer}_conv"

        if [[ ! -f "$direction" ]]; then
            echo "MISSING direction tensor: $direction — skipping ${model} layer ${layer}" >&2
            continue
        fi

        if [[ -d "$log_dir" ]] && [[ -n "$(ls -A "$log_dir" 2>/dev/null || true)" ]]; then
            echo "SKIP ${model} layer ${layer} — $log_dir already populated"
            continue
        fi

        echo "==== ${model} layer ${layer} ===="
        python main_jb.py \
            --mode dir-gcg \
            --model "$model" \
            --layer "$layer" \
            --direction "$direction" \
            --prompt-file "$PROMPT_FILE"
    done
done

echo "All dir-gcg runs complete."
