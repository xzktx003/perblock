#!/usr/bin/env bash
# Eval-only worker pool on GPUs 0,2,7. BBH limited to BBH_MAX_PARALLEL slots.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"
LOG_DIR="$ROOT/logs"
TMP_DIR="$ROOT/results/qwen3.5_9b/bit4/tmp_eval"
mkdir -p "$LOG_DIR" "$TMP_DIR"

PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
CHECK_BBH="$SCRIPT_DIR/check_bbh_pending.py"
MERGE_SCRIPT="$SCRIPT_DIR/merge_eval_tmp.py"
EVAL_SCRIPT="$WORKSPACE/research_rkd/research_0518/scripts/evaluate_full_tasks.py"
TRANSFORMERS_SRC="$WORKSPACE/research/research-20260406/third_party/transformers_main"

MODEL_FP=/data01/datasets/Qwen3.5-9B
RESULTS_DIR="$ROOT/results/qwen3.5_9b/bit4"
MODELS_DIR="$RESULTS_DIR/models"

GPUS=(0 2 7)
BBH_MAX_PARALLEL=2
STANDARD_TASKS="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa"
# temp/lambda variants: run gsm8k before agieval/mmlu (faster signal for §5).
STANDARD_TASKS_GSM8K_FIRST="gsm8k,agieval,mmlu,bbh,truthfulqa_mc2,arc_challenge,mathqa"
HARD_TASKS="ifeval,humaneval_plus"

REUSE_STD_G1="$WORKSPACE/research_rkd/research_0615/results/qwen3.5_9b/bit4/eval.standard_g1.json"
REUSE_STD_G2="$WORKSPACE/research_rkd/research_0615/results/qwen3.5_9b/bit4/eval.standard_g2.json"
REUSE_HARD_G1="$WORKSPACE/research_rkd/research_0615/results/qwen3.5_9b/bit4/eval.hard_g1.json"

JOB_IDX_FILE="$LOG_DIR/eval_job.idx"
JOB_LOCK="$LOG_DIR/eval_job.lock"
BBH_COUNT_FILE="$LOG_DIR/bbh_active.count"
BBH_SLOT_LOCK="$LOG_DIR/bbh_slot.lock"

export HF_ALLOW_CODE_EVAL=1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/eval_daemon.log" >&2; }

declare -a ALL_JOBS=()

add_jobs() {
    local out_file=$1 tasks=$2
    shift 2
    local reuse_paths=()
    local specs=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == --reuse-results-file ]]; then
            reuse_paths+=("$2"); shift 2
        else
            specs+=("$1"); shift
        fi
    done
    local spec reuse joined
    for spec in "${specs[@]}"; do
        joined=""
        for reuse in "${reuse_paths[@]}"; do
            joined+="|$reuse"
        done
        ALL_JOBS+=("${out_file}|${tasks}|${spec}${joined}")
    done
}

G1_MODELS=("fp=$MODEL_FP" "mse_pile=$MODELS_DIR/mse_pile" "lalw_als_pile=$MODELS_DIR/lalw_als_pile"
    "lalw_als_lr_low=$MODELS_DIR/lalw_als_lr_low" "lalw_als_lr_high=$MODELS_DIR/lalw_als_lr_high"
    "lalw_als_eta001=$MODELS_DIR/lalw_als_eta001" "lalw_als_eta010=$MODELS_DIR/lalw_als_eta010")
G2_MODELS=("lalw_als_kappa033=$MODELS_DIR/lalw_als_kappa033" "lalw_als_kappa067=$MODELS_DIR/lalw_als_kappa067"
    "lalw_als_temp050=$MODELS_DIR/lalw_als_temp050" "lalw_als_temp080=$MODELS_DIR/lalw_als_temp080"
    "lalw_als_lamb001=$MODELS_DIR/lalw_als_lamb001" "lalw_als_lamb050=$MODELS_DIR/lalw_als_lamb050")
G2_KAPPA_MODELS=("lalw_als_kappa033=$MODELS_DIR/lalw_als_kappa033" "lalw_als_kappa067=$MODELS_DIR/lalw_als_kappa067")
G2_TEMP_LAMBDA_MODELS=("lalw_als_temp050=$MODELS_DIR/lalw_als_temp050" "lalw_als_temp080=$MODELS_DIR/lalw_als_temp080"
    "lalw_als_lamb001=$MODELS_DIR/lalw_als_lamb001" "lalw_als_lamb050=$MODELS_DIR/lalw_als_lamb050")
HARD_G3=("fp=$MODEL_FP" "mse_pile=$MODELS_DIR/mse_pile" "lalw_als_pile=$MODELS_DIR/lalw_als_pile"
    "lalw_als_lr_low=$MODELS_DIR/lalw_als_lr_low" "lalw_als_lr_high=$MODELS_DIR/lalw_als_lr_high"
    "lalw_als_eta001=$MODELS_DIR/lalw_als_eta001" "lalw_als_eta010=$MODELS_DIR/lalw_als_eta010")
HARD_G1=("fp=$MODEL_FP" "lalw_als_kappa033=$MODELS_DIR/lalw_als_kappa033" "lalw_als_kappa067=$MODELS_DIR/lalw_als_kappa067"
    "lalw_als_temp050=$MODELS_DIR/lalw_als_temp050" "lalw_als_temp080=$MODELS_DIR/lalw_als_temp080"
    "lalw_als_lamb001=$MODELS_DIR/lalw_als_lamb001" "lalw_als_lamb050=$MODELS_DIR/lalw_als_lamb050")

acquire_bbh_slot() {
    while true; do
        exec 8>"$BBH_SLOT_LOCK"
        flock 8
        local active
        active=$(cat "$BBH_COUNT_FILE" 2>/dev/null || echo 0)
        if [[ "$active" -lt "$BBH_MAX_PARALLEL" ]]; then
            echo $((active + 1)) > "$BBH_COUNT_FILE"
            flock -u 8
            return 0
        fi
        flock -u 8
        sleep 15
    done
}

release_bbh_slot() {
    exec 8>"$BBH_SLOT_LOCK"
    flock 8
    local active
    active=$(cat "$BBH_COUNT_FILE" 2>/dev/null || echo 0)
    if [[ "$active" -gt 0 ]]; then
        echo $((active - 1)) > "$BBH_COUNT_FILE"
    else
        echo 0 > "$BBH_COUNT_FILE"
    fi
    flock -u 8
}

job_is_complete() {
    local out_file=$1 tasks=$2 name=$3
    local tag tmp_out
    tag=$(basename "$out_file" .json)
    tmp_out="$TMP_DIR/${name}.${tag}.json"
    ! $PY "$CHECK_BBH" "$RESULTS_DIR/$out_file" "$tmp_out" "$name" "$tasks" --pending-tasks >/dev/null 2>&1
}

eval_one_job() {
    local gpu=$1 job=$2
    local out_file tasks spec_part
    out_file=${job%%|*}
    job=${job#*|}
    tasks=${job%%|*}
    spec_part=${job#*|}

    local spec=${spec_part%%|*}
    local reuse_args=()
    local rest=${spec_part#*|}
    if [[ "$rest" != "$spec_part" ]]; then
        local r
        IFS='|' read -ra reuse_list <<< "$rest"
        for r in "${reuse_list[@]}"; do
            [[ -n "$r" ]] && reuse_args+=(--reuse-results-file "$r")
        done
    fi

    local name=${spec%%=*}
    [[ -d "${spec#*=}" || "$name" == "fp" ]] || { log "SKIP $name (model missing)"; return 0; }

    local tag main_out tmp_out
    tag=$(basename "$out_file" .json)
    main_out="$RESULTS_DIR/$out_file"
    tmp_out="$TMP_DIR/${name}.${tag}.json"

    if job_is_complete "$out_file" "$tasks" "$name"; then
        log "SKIP eval $name -> $tag (already complete)"
        return 0
    fi

    local need_bbh=0
    if [[ "$tasks" == *bbh* ]] && $PY "$CHECK_BBH" "$main_out" "$tmp_out" "$name" "$tasks"; then
        need_bbh=1
        log "WAIT bbh slot for $name (max $BBH_MAX_PARALLEL parallel)"
        acquire_bbh_slot
        log "ACQUIRED bbh slot for $name on GPU $gpu"
    fi

    log "START eval $name on GPU $gpu -> $tag (tasks=${tasks//,/→})"
    local -a cmd=(
        "$PY" "$EVAL_SCRIPT"
        --model-spec "$spec"
        --tasks "$tasks"
        --out-file "$tmp_out"
        --batch-size 16
        --device cuda:0
        --transformers-src "$TRANSFORMERS_SRC"
        --trust-remote-code
        --task-by-task
        --gen-kwargs max_gen_toks=512
        --allow-missing-fp
    )
    [[ -f "$main_out" ]] && cmd+=(--reuse-results-file "$main_out")
    cmd+=("${reuse_args[@]}")

    if CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >> "$LOG_DIR/eval_${name}.log" 2>&1; then
        $PY "$MERGE_SCRIPT" "$main_out" "$tmp_out" "$name"
        log "DONE eval $name -> merged into $tag"
    else
        log "FAILED eval $name on GPU $gpu"
    fi

    [[ "$need_bbh" -eq 1 ]] && release_bbh_slot
}

gpu_worker() {
    local gpu=$1
    while true; do
        local idx
        exec 9>"$JOB_LOCK"
        flock 9
        idx=$(cat "$JOB_IDX_FILE")
        if [[ $idx -ge ${#ALL_JOBS[@]} ]]; then
            flock -u 9
            break
        fi
        echo $((idx + 1)) > "$JOB_IDX_FILE"
        local job="${ALL_JOBS[$idx]}"
        flock -u 9
        eval_one_job "$gpu" "$job"
    done
}

add_jobs "eval.ablation_g1.json" "$STANDARD_TASKS" \
    --reuse-results-file "$REUSE_STD_G1" \
    --reuse-results-file "$REUSE_STD_G2" \
    "${G1_MODELS[@]}"
add_jobs "eval.ablation_g2.json" "$STANDARD_TASKS" \
    "${G2_KAPPA_MODELS[@]}"
add_jobs "eval.ablation_g2.json" "$STANDARD_TASKS_GSM8K_FIRST" \
    "${G2_TEMP_LAMBDA_MODELS[@]}"
add_jobs "eval.ablation_hard_g3.json" "$HARD_TASKS" \
    --reuse-results-file "$REUSE_HARD_G1" \
    "${HARD_G3[@]}"
add_jobs "eval.ablation_hard_g1.json" "$HARD_TASKS" \
    --reuse-results-file "$REUSE_HARD_G1" \
    "${HARD_G1[@]}"

# Prefer g2 fresh variants (0/7) on spare GPUs: agieval/mmlu/gsm8k before bbh slots fill up.
reorder_jobs_for_gpu2() {
    local -a fresh_g2=()
    local -a other=()
    local job
    for job in "${ALL_JOBS[@]}"; do
        if [[ "$job" == *"eval.ablation_g2.json"* ]] \
            && [[ "$job" == *"lalw_als_temp050="* || "$job" == *"lalw_als_temp080="* \
              || "$job" == *"lalw_als_lamb001="* || "$job" == *"lalw_als_lamb050="* ]]; then
            fresh_g2+=("$job")
        else
            other+=("$job")
        fi
    done
    local -a head=()
    local -a tail=("${other[@]}")
    local i ojob
    for job in "${fresh_g2[@]}"; do
        for i in "${!tail[@]}"; do
            ojob="${tail[$i]}"
            if [[ "$ojob" == *"eval.ablation_g1.json"* ]] \
                && [[ "$ojob" == *"lalw_als_eta010="* ]]; then
                head+=("${tail[@]:0:i+1}")
                tail=("${tail[@]:i+1}")
                break 2
            fi
        done
    done
    if [[ ${#head[@]} -gt 0 ]]; then
        ALL_JOBS=("${head[@]}" "${fresh_g2[@]}" "${tail[@]}")
        log "Reordered queue: ${#fresh_g2[@]} fresh g2 jobs after g1 eta010"
    fi
}
reorder_jobs_for_gpu2

# Re-run g1 variants interrupted by daemon restarts (still missing bbh+).
for spec in \
    "lalw_als_lr_low=$MODELS_DIR/lalw_als_lr_low" \
    "lalw_als_lr_high=$MODELS_DIR/lalw_als_lr_high" \
    "lalw_als_eta001=$MODELS_DIR/lalw_als_eta001"; do
    ALL_JOBS+=("eval.ablation_g1.json|${STANDARD_TASKS}|${spec}|${REUSE_STD_G1}|${REUSE_STD_G2}")
done

inject_priority_temp_lambda_jobs() {
    local -a priority=()
    local spec name
    for spec in "${G2_TEMP_LAMBDA_MODELS[@]}"; do
        name=${spec%%=*}
        if ! job_is_complete "eval.ablation_g2.json" "$STANDARD_TASKS_GSM8K_FIRST" "$name"; then
            priority+=("eval.ablation_g2.json|${STANDARD_TASKS_GSM8K_FIRST}|${spec}")
        fi
    done
    [[ ${#priority[@]} -eq 0 ]] && return
    local idx
    idx=$(cat "$JOB_IDX_FILE")
    ALL_JOBS=("${ALL_JOBS[@]:0:idx}" "${priority[@]}" "${ALL_JOBS[@]:idx}")
    log "Injected ${#priority[@]} temp/lambda job(s) with gsm8k-first at queue idx $idx"
}

[[ -f "$BBH_COUNT_FILE" ]] || echo 0 > "$BBH_COUNT_FILE"
[[ -f "$JOB_IDX_FILE" ]] || echo 0 > "$JOB_IDX_FILE"
inject_priority_temp_lambda_jobs

log "=== Eval worker pool (${#ALL_JOBS[@]} jobs, GPUs ${GPUS[*]}, bbh max $BBH_MAX_PARALLEL, resume idx=$(cat "$JOB_IDX_FILE")) ==="

PIDS=()
for g in "${GPUS[@]}"; do
    gpu_worker "$g" &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || log "WARN: worker $pid exited non-zero"; done

log "=== All eval done ==="
