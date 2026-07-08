#!/usr/bin/env bash
# RLAS eval on GPU 0 (standard 7) / GPU 7 (hard 2), auto-merge + collect
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"
LOG_DIR="$ROOT/logs"
TMP_DIR="$ROOT/results/qwen3.5_9b/bit4/tmp_eval"
mkdir -p "$LOG_DIR" "$TMP_DIR"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"
MODEL="/data01/home/chenzx/project/auto-round/research_rkd/research_0623/results/qwen3.5_9b/bit4/models/tlas_pile"
STANDARD_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"

export HF_ALLOW_CODE_EVAL=1
export PYTHONPATH="${TRANSFORMERS_SRC}/src:${PYTHONPATH:-}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG_DIR/eval.log"; echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2; }

kill_existing() {
    pkill -f 'evaluate_full_tasks.py.*tlas_pile' 2>/dev/null || true
    sleep 2
    pkill -9 -f 'evaluate_full_tasks.py.*tlas_pile' 2>/dev/null || true
}

launch() {
    local gpu=$1 tasks=$2 out=$3 logf=$4
    setsid env CUDA_VISIBLE_DEVICES=$gpu nohup "$PY" -u "$EVAL_SCRIPT" \
        --model-spec "tlas_pile=$MODEL" \
        --tasks "$tasks" \
        --out-file "$out" \
        --batch-size 16 \
        --device cuda:0 \
        --transformers-src "$TRANSFORMERS_SRC" \
        --trust-remote-code \
        --task-by-task \
        --gen-kwargs "max_gen_toks=512" \
        --allow-missing-fp \
        > "$logf" 2>&1 &
    local pid=$!
    log "GPU $gpu (PID $pid): $tasks -> $out"
    echo "$pid"
}

case "${1:-start}" in
    start)
        kill_existing
        PID0=$(launch 0 "$STANDARD_TASKS" \
            "$TMP_DIR/tlas_g0.json" "$LOG_DIR/eval_tlas_g0.log")
        PID7=$(launch 7 "ifeval,humaneval_plus" \
            "$TMP_DIR/tlas_g7.json" "$LOG_DIR/eval_tlas_g7.log")
        printf '%s\n' "$PID0" "$PID7" > "$LOG_DIR/eval_pids.txt"
        log "Started PIDs: GPU0=$PID0 GPU7=$PID7"
        bash "$SCRIPT_DIR/start_eval_daemon.sh"
        ;;
    merge)
        "$PY" "$SCRIPT_DIR/merge_tlas_eval.py"
        "$PY" "$SCRIPT_DIR/collect_results.py"
        ;;
    status)
        echo "=== eval_pids.txt ==="
        cat "$LOG_DIR/eval_pids.txt" 2>/dev/null || true
        echo "=== processes ==="
        while IFS= read -r pid; do
            [[ -z "$pid" || ! "$pid" =~ ^[0-9]+$ ]] && continue
            ps -p "$pid" -o pid,etime,cmd 2>/dev/null || echo "PID $pid done"
        done < "$LOG_DIR/eval_pids.txt" 2>/dev/null
        echo "=== GPU 0/7 ==="
        nvidia-smi -i 0,7 --query-compute-apps=pid,used_memory --format=csv 2>/dev/null || true
        ;;
    *)
        echo "Usage: $0 {start|merge|status}"
        exit 1
        ;;
esac
