LOG_PATH=$1
MODEL_NAME=${2:-llama-3}
VECTOR_PREFIX=${3:-}
VECTOR_DIR=${4:-}
RESULTS_PATH="${LOG_PATH}_results.json"

DETECT_ARGS=()
[ -n "$VECTOR_PREFIX" ] && DETECT_ARGS+=(--vector-prefix "$VECTOR_PREFIX")
[ -n "$VECTOR_DIR" ] && DETECT_ARGS+=(--vector-dir "$VECTOR_DIR")

python test_jbmitigation.py --extract-logs "$LOG_PATH"
python test_jbmitigation.py --detect --model-name "$MODEL_NAME" --data-path "$RESULTS_PATH" "${DETECT_ARGS[@]}"
python test_jbmitigation.py --eval-detection --model-name "$MODEL_NAME" --data-path "$RESULTS_PATH"
