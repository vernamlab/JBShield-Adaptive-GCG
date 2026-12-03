#!/bin/bash
# Launch the full joint-gcg --joint-stop jbgcg grid in a detached tmux session so it
# survives logout. Reattach later with:  tmux attach -t jbstop
# Follow without attaching:              tail -f logs_jbshield_jbstop_stdout/grid.log
# Stop everything:                       tmux kill-session -t jbstop
#
# The grid script itself resumes: runs whose results JSON already exists are skipped,
# so re-running this after an interruption picks up where it left off.

set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$(pwd)

SESSION=${SESSION:-jbstop}
PHASE=${PHASE:-all}
GPUS=${GPUS:-1 2 3 4 5}

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists — attach with: tmux attach -t $SESSION" >&2
    exit 1
fi

mkdir -p logs_jbshield_jbstop_stdout

# `python` must resolve to the project environment inside the detached tmux shell, which does
# not source the interactive profile. Prefer a local .venv; otherwise forward the launching
# shell's PATH (e.g. an active `pipenv shell`). HF_HOME is forwarded only if the caller set
# one, so no machine-specific cache path is baked in.
if [ -x "$REPO/.venv/bin/python" ]; then
    ENV_PREFIX="export PATH=$REPO/.venv/bin:\$PATH; "
else
    ENV_PREFIX="export PATH='$PATH'; "
fi
[ -n "${HF_HOME:-}" ] && ENV_PREFIX="${ENV_PREFIX}export HF_HOME='$HF_HOME'; "

tmux new-session -d -s "$SESSION" -c "$REPO" \
    "${ENV_PREFIX}\
     GPUS='$GPUS' PHASE='$PHASE' ./scripts/run_joint_gcg_jbstop_all.sh \
       2>&1 | tee -a logs_jbshield_jbstop_stdout/grid.log; \
     echo; echo \"grid exited \$(date '+%F %T')\"; exec bash"

echo "Launched '$SESSION' (PHASE=$PHASE, GPUS=$GPUS)."
echo "  attach:  tmux attach -t $SESSION"
echo "  follow:  tail -f $REPO/logs_jbshield_jbstop_stdout/grid.log"
echo "  stop:    tmux kill-session -t $SESSION"
