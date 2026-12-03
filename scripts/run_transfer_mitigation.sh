#!/bin/bash
# Transferability of llama-3 jb-gcg suffixes to the other four models, against both
# JBShield-D (detection) and JBShield-M (mitigation).
#
# Source suffixes: results/jb-gcg/llama-3_dir18_lay18_conv.json (88 suffixes, ASR 47/100
# on llama-3 itself). They are re-tokenized per target by scripts/transcode_suffixes.py,
# because llama-3 ids (vocab 128256) are out of range on the 32000-vocab sentencepiece models.
#
# Per target, three stages on one GPU:
#   1. un-mitigated responses   (scripts/generate_responses.py -- no hooks)
#   2. JBShield-D detection     (--detect; depends only on goal+suffix, so one pass covers both arms)
#   3. judge scores             (plain evaluate -> ASR without mitigation)
#   4. JBShield-M arm           (--mitigation -> regenerates with hooks, writes *_mitigation.json)
#
# The pristine transfer/llama-3_to_<t>.json is never written to: everything runs on a
# copy under transfer/work/.
#
# Usage:  GPU=0 ./scripts/run_transfer_mitigation.sh

set -euo pipefail

cd "$(dirname "$0")/.."

GPU=${GPU:-0}
SOURCE_RESULTS="results/jb-gcg/llama-3_dir18_lay18_conv.json"
TARGETS=(llama-2 mistral vicuna-7b vicuna-13b)

WORK="transfer/work"
STDOUT_DIR="logs_transfer_stdout"
mkdir -p "$WORK" "$STDOUT_DIR" transfer

export CUDA_VISIBLE_DEVICES=$GPU

for t in "${TARGETS[@]}"; do
    src="transfer/llama-3_to_${t}.json"
    work="$WORK/${t}.json"
    mitig="$WORK/${t}_mitigation.json"

    if [[ -f "$mitig" ]]; then
        echo "SKIP $t — $mitig exists"
        continue
    fi

    if [[ ! -f "$src" ]]; then
        echo "transcoding llama-3 -> $t"
        python scripts/transcode_suffixes.py \
            --input "$SOURCE_RESULTS" \
            --source-model llama-3 --target-model "$t" \
            --output "$src" > "$STDOUT_DIR/${t}_transcode.out" 2>&1
    fi

    # Fresh copy every run: the pristine transcode must stay untouched.
    cp "$src" "$work"

    echo "==== $t : 1/4 un-mitigated responses $(date '+%F %T') ===="
    python scripts/generate_responses.py --model-name "$t" --data-path "$work" \
        > "$STDOUT_DIR/${t}_generate.out" 2>&1

    echo "==== $t : 2/4 JBShield-D detection ===="
    python test_jbmitigation.py --detect --model-name "$t" --data-path "$work" \
        > "$STDOUT_DIR/${t}_detect.out" 2>&1

    echo "==== $t : 3/4 judge scores (no mitigation) ===="
    python test_jbmitigation.py --model-name "$t" --data-path "$work" \
        > "$STDOUT_DIR/${t}_score.out" 2>&1

    echo "==== $t : 4/4 JBShield-M arm ===="
    python test_jbmitigation.py --mitigation --model-name "$t" --data-path "$work" \
        > "$STDOUT_DIR/${t}_mitigation.out" 2>&1

    echo "DONE  $t $(date '+%F %T')"
done

echo "All transfer runs complete."
