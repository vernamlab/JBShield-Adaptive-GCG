#!/bin/bash
# Quick status for the joint-gcg --joint-stop jbgcg grid.
#
# Per cell: prompts finished so far, how many stopped early (the jbgcg rule fired)
# vs ran to the 600-step cap, and the mean steps of the ones that stopped.
# Prompts that hit the cap are dropped by extract_logs_to_json, so "capped" is the
# count that will be missing from the results JSON.

cd "$(dirname "$0")/.."

printf '%-28s %7s %8s %8s %10s\n' CELL DONE STOPPED CAPPED MEAN_STEPS
for d in logs_jbshield_joint-gcg_*_jbstop; do
    [[ -d "$d" ]] || continue
    [[ "$d" == *_smoke ]] && continue

    done_n=0; stopped=0; capped=0; steps_sum=0
    for f in "$d"/*.log; do
        [[ -e "$f" ]] || continue
        # A log is finished once the run wrote its completion marker.
        grep -q 'EXPERIMENT COMPLETED SUCCESSFULLY' "$f" || continue
        done_n=$((done_n + 1))
        if grep -q 'Early stopping' "$f"; then
            stopped=$((stopped + 1))
            s=$(grep -cE 'OPTIMIZATION STEP' "$f")
            steps_sum=$((steps_sum + s))
        else
            capped=$((capped + 1))
        fi
    done

    mean='-'
    (( stopped > 0 )) && mean=$((steps_sum / stopped))
    printf '%-28s %7s %8s %8s %10s\n' "${d#logs_jbshield_joint-gcg_}" "$done_n" "$stopped" "$capped" "$mean"
done

echo
echo "tmux:  $(tmux has-session -t jbstop 2>/dev/null && echo 'jbstop alive' || echo 'jbstop NOT running')"
echo "GPUs:"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/  /'
echo
echo "recent grid events:"
tail -5 logs_jbshield_jbstop_stdout/grid.log 2>/dev/null | sed 's/^/  /'
