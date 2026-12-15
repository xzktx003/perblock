#!/usr/bin/env bash
set -euo pipefail

# Args: physical GPU list, model key, condition, checkpoint, output directory.
GPU_LIST=${1:?GPU list required}
MODEL_KEY=${2:?model key required}
CONDITION=${3:?condition required}
MODEL=${4:?model checkpoint required}
OUT=${5:?output directory required}
MAX_MEMORY=${6:?per-GPU memory cap required}
# IFEval's pinned task allows 1280 generated tokens per prompt. Use a larger
# inference batch for the two largest active Qwen models; response caching lets
# a restarted run reuse prompts already completed under the same generation
# protocol.
BATCH_SIZE=1
case "$MODEL_KEY" in
  qwen3_4b_*_ifeval) BATCH_SIZE=4 ;;
  qwen3_32b_*_ifeval|qwen3_8_27b_*_ifeval) BATCH_SIZE=16 ;;
  qwen3_8b_*_ifeval|qwen3_14b_*_ifeval) BATCH_SIZE=4 ;;
  llama31_8b_*_ifeval|llama31_8b_spcr_e15) BATCH_SIZE=4 ;;
  llama31_70b_*_ifeval) BATCH_SIZE=4 ;;
esac

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
IFEVAL_SCRIPT="$PROJECT_ROOT/code/research_propagation/evaluate_ifeval_lm_eval_cached_20261023.py"

mkdir -p "$OUT"
# Serialize duplicate dispatches that resolve to the same result directory.
exec 9>"$OUT/.ifeval_runner.lock"
flock -x 9

complete_artifact_valid() {
  "$PYTHON" - "$OUT" "$MODEL_KEY" "$CONDITION" "$PROJECT_ROOT/report" <<'PY'
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
model_key = sys.argv[2]
condition = sys.argv[3]
report_dir = Path(sys.argv[4]).resolve()
result_path = out / f"{model_key}.json"
samples_path = out / f"{model_key}_samples.jsonl"
stdout_path = out / "stdout.log"
if model_key.startswith("qwen3_8_27b_"):
    thinking = True
elif model_key.startswith("qwen3_"):
    thinking = False
else:
    thinking = None  # Non-Qwen chat templates do not expose Qwen's thinking switch.

try:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    generation = payload.get("generation") or {}
    generation_thinking = generation.get("enable_thinking")
    thinking_valid = generation_thinking is thinking
    score = float(payload["table_score_percent"])
    if not (
        payload.get("complete") is True
        and payload.get("task") == "ifeval"
        and payload.get("model_key") == model_key
        and payload.get("condition") == condition
        and payload.get("lm_eval_version") == "0.4.4"
        and payload.get("protocol_version") == "ifeval_explicit_chat_template_v2"
        and int(payload.get("num_prompts", 0)) == 541
        and payload.get("table_metric") == "prompt_level_strict_acc,none"
        and (
            not model_key.startswith("llama31_70b_")
            or payload.get("cuda_only_device_map") is True
        )
        and thinking_valid
        and generation.get("think_end_token") == ("</think>" if thinking else None)
        and generation.get("chat_template_control_applied") is (thinking is not None)
        and generation.get("think_trace_filter_applied") is (thinking is True)
        and generation.get("think_trace_policy") == (
            "remove_text_through_first_closing_think_tag" if thinking is True else None
        )
        and isinstance(payload.get("checkpoint_fingerprint"), str)
        and len(payload["checkpoint_fingerprint"]) == 64
        and math.isfinite(score)
        and 0.0 <= score <= 100.0
    ):
        raise ValueError("result metadata does not match the complete IFEval protocol")

    samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines()]
    if len(samples) != 541:
        raise ValueError("sample output is not complete")
    doc_ids = [sample.get("doc_id") for sample in samples]
    if all(doc_id is not None for doc_id in doc_ids) and len(set(doc_ids)) != 541:
        raise ValueError("sample output contains duplicate doc_id values")

    report_path = None
    for line in reversed(stdout_path.read_text(encoding="utf-8").splitlines()):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        recorded_output = record.get("output")
        if (
            isinstance(recorded_output, str)
            and Path(recorded_output).resolve() == result_path.resolve()
            and record.get("report")
        ):
            report_path = Path(record["report"])
            break
    if (
        report_path is None
        or not report_path.is_file()
        or report_path.parent.resolve() != report_dir
    ):
        expected_report_fragment = f"- 指标：`{result_path}`"
        for candidate in sorted(
            report_dir.glob(f"{model_key}_ifeval_*_实验报告.md"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ):
            try:
                report_text = candidate.read_text(encoding="utf-8")
            except OSError:
                continue
            if (
                expected_report_fragment in report_text
                and f"{score:.4f}%" in report_text
                and "541 / 541" in report_text
            ):
                report_path = candidate
                break
    if (
        report_path is None
        or report_path.parent.resolve() != report_dir
        or not report_path.is_file()
        or report_path.stat().st_size == 0
    ):
        raise ValueError("timestamped experiment report is missing or unlinked")
except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
    sys.exit(1)
PY
}

reuse_completed_artifact() {
  "$PYTHON" - "$OUT" "$MODEL_KEY" "$CONDITION" "$MODEL" "$PROJECT_ROOT/report" "$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021" <<'PY'
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

out = Path(sys.argv[1])
model_key, condition = sys.argv[2], sys.argv[3]
model, report_dir, results_root = Path(sys.argv[4]).resolve(), Path(sys.argv[5]).resolve(), Path(sys.argv[6])
thinking = True if model_key.startswith("qwen3_8_27b_") else False if model_key.startswith("qwen3_") else None
known_metadata = {
    "config.json", "generation_config.json", "quantization_config.json",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt",
}
weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".model", ".tiktoken"}
files = [p for p in model.rglob("*") if p.is_file() and (p.name in known_metadata or p.suffix in weight_suffixes)]
if not any(p.suffix in weight_suffixes for p in files):
    sys.exit(1)
manifest = [{
    "path": p.relative_to(model).as_posix(), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
} for p in sorted(files)]
fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

for result in sorted(results_root.glob(f"{model_key}_*/{model_key}.json"), key=lambda p: p.stat().st_mtime, reverse=True):
    source = result.parent
    samples = source / f"{model_key}_samples.jsonl"
    completion = source / "COMPLETED.txt"
    if not completion.is_file() or (source / "FAILED.txt").exists() or not samples.is_file():
        continue
    try:
        payload = json.loads(result.read_text(encoding="utf-8"))
        generation = payload.get("generation") or {}
        if not (
            payload.get("complete") is True
            and payload.get("task") == "ifeval"
            and payload.get("model_key") == model_key
            and payload.get("condition") == condition
            and Path(payload.get("model", "")).resolve() == model
            and payload.get("lm_eval_version") == "0.4.4"
            and payload.get("protocol_version") == "ifeval_explicit_chat_template_v2"
            and int(payload.get("num_prompts", 0)) == 541
            and payload.get("table_metric") == "prompt_level_strict_acc,none"
            and payload.get("checkpoint_fingerprint") == fingerprint
            and generation.get("enable_thinking") is thinking
            and generation.get("think_end_token") == ("</think>" if thinking else None)
            and generation.get("chat_template_control_applied") is (thinking is not None)
            and generation.get("think_trace_filter_applied") is (thinking is True)
            and generation.get("think_trace_policy") == (
                "remove_text_through_first_closing_think_tag" if thinking is True else None
            )
            and math.isfinite(float(payload["table_score_percent"]))
            and 0.0 <= float(payload["table_score_percent"]) <= 100.0
        ):
            continue
        sample_rows = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines()]
        if len(sample_rows) != 541:
            continue
        doc_ids = [row.get("doc_id") for row in sample_rows]
        if all(value is not None for value in doc_ids) and len(set(doc_ids)) != 541:
            continue
        report = None
        for line in reversed((source / "stdout.log").read_text(encoding="utf-8").splitlines()):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidate = Path(record.get("report", ""))
            if (
                Path(record.get("output", "")).resolve() == result.resolve()
                and candidate.is_file()
                and candidate.parent.resolve() == report_dir
            ):
                report = candidate
                break
        if report is None:
            continue
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        continue

    target_result = out / f"{model_key}.json"
    target_samples = out / f"{model_key}_samples.jsonl"
    shutil.copy2(result, target_result)
    shutil.copy2(samples, target_samples)
    (out / "stdout.log").write_text(json.dumps({
        "output": str(target_result), "report": str(report), "reused_complete_result": str(result),
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "config.txt").write_text(
        f"model_key={model_key}\ncondition={condition}\nmodel={model}\n"
        f"reused_complete_result={result}\nreused_report={report}\n",
        encoding="utf-8",
    )
    (out / "COMPLETED.txt").write_text(
        f"status=complete\ncompleted_at={__import__('datetime').datetime.now().astimezone().isoformat()}\n"
        f"result={target_result}\nreused_existing_result={result}\n",
        encoding="utf-8",
    )
    print(f"reused complete IFEval result: {result}")
    sys.exit(0)
sys.exit(1)
PY
}

if [[ ! -s "$MODEL/config.json" ]]; then
  printf 'status=failed\nreason=checkpoint_config_missing\nmodel=%s\n' "$MODEL" > "$OUT/FAILED.txt"
  exit 2
fi
if [[ -e "$OUT/$MODEL_KEY.json" ]]; then
  if complete_artifact_valid; then
    if [[ -f "$OUT/FAILED.txt" ]]; then
      mv "$OUT/FAILED.txt" "$OUT/WRAPPER_FAILURE_$(date +%Y%m%d-%H%M%S).txt"
    fi
    printf 'status=complete\ncompleted_at=%s\nresult=%s\nrecovered_existing_artifacts=true\n' \
      "$(date --iso-8601=seconds)" "$OUT/$MODEL_KEY.json" > "$OUT/COMPLETED.txt"
    exit 0
  fi
  printf 'status=failed\nreason=refusing_to_overwrite_existing_result\n' > "$OUT/FAILED.txt"
  exit 2
fi

# Serialize requests for the same model/checkpoint, then reuse an existing complete
# result from any run directory before allocating a GPU for a duplicate evaluation.
LOCK_DIR="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/logs/ifeval_checkpoint_locks"
mkdir -p "$LOCK_DIR"
LOCK_KEY=$("$PYTHON" -c 'import hashlib, pathlib, sys; print(hashlib.sha256((sys.argv[1]+"\\0"+str(pathlib.Path(sys.argv[2]).resolve())).encode()).hexdigest())' "$MODEL_KEY" "$MODEL")
exec 8>"$LOCK_DIR/$LOCK_KEY.lock"
flock -x 8
if reuse_completed_artifact; then
  complete_artifact_valid
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1 PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

printf 'gpus=%s\nmodel_key=%s\ncondition=%s\nmodel=%s\nmax_memory_per_gpu=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$MODEL_KEY" "$CONDITION" "$MODEL" "$MAX_MEMORY" "$(date --iso-8601=seconds)" > "$OUT/config.txt"
THINKING_MODE=template_default
THINK_END_TOKEN=none
if [[ "$MODEL_KEY" == qwen3_8_27b_* ]]; then
  THINKING_MODE=true
  THINK_END_TOKEN='</think>'
elif [[ "$MODEL_KEY" == qwen3_* ]]; then
  THINKING_MODE=false
fi
printf 'enable_thinking=%s\nthink_end_token=%s\n' "$THINKING_MODE" "$THINK_END_TOKEN" >> "$OUT/config.txt"
printf 'batch_size=%s\n' "$BATCH_SIZE" >> "$OUT/config.txt"

DEVICE_MAP_ARGS=()
if [[ "$MODEL_KEY" == llama31_70b_* ]]; then
  DEVICE_MAP_ARGS+=(--require-cuda-only-device-map)
fi

set +e
"$PYTHON" -u "$IFEVAL_SCRIPT" \
  --model "$MODEL" --model-key "$MODEL_KEY" --condition "$CONDITION" \
  --output "$OUT/$MODEL_KEY.json" --batch-size "$BATCH_SIZE" --dtype bfloat16 \
  --device cuda:0 --device-map auto --max-memory-per-gpu "$MAX_MEMORY" \
  --trust-remote-code "${DEVICE_MAP_ARGS[@]}" > "$OUT/stdout.log" 2> "$OUT/stderr.log"
status=$?
set -e

if complete_artifact_valid; then
  recovered=false
  if (( status != 0 )); then
    recovered=true
    if [[ -f "$OUT/FAILED.txt" ]]; then
      mv "$OUT/FAILED.txt" "$OUT/WRAPPER_FAILURE_$(date +%Y%m%d-%H%M%S).txt"
    fi
  fi
  printf 'status=complete\ncompleted_at=%s\nresult=%s\nreconciled_after_wrapper_exit=%s\nwrapper_exit_code=%s\n' \
    "$(date --iso-8601=seconds)" "$OUT/$MODEL_KEY.json" "$recovered" "$status" > "$OUT/COMPLETED.txt"
else
  status=${status:-1}
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' \
    "$status" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"
  exit "${status:-1}"
fi
