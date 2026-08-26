#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import datasets.config as datasets_config
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(LEGACY_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_DIR))


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source_from_argv() -> None:
    transformers_src = get_argv_value("--transformers-src")
    if not transformers_src:
        return
    from model_utils import enable_transformers_source

    enable_transformers_source(transformers_src)


maybe_enable_transformers_source_from_argv()

from auto_round.eval.evaluation import simple_evaluate_user_model
from model_utils import load_tokenizer_and_model

DEFAULT_TASKS = [
    "boolq",
    "piqa",
    "hellaswag",
    "arc_challenge",
    "winogrande",
    "mathqa",
]

PRIMARY_METRIC_PREFERENCES = {
    "boolq": ["acc,none"],
    "piqa": ["acc,none", "acc_norm,none"],
    "hellaswag": ["acc_norm,none", "acc,none"],
    "arc_challenge": ["acc_norm,none", "acc,none"],
    "winogrande": ["acc,none"],
    "mathqa": ["acc_norm,none", "acc,none"],
    "gsm8k": ["exact_match,flexible-extract", "exact_match,strict-match", "exact_match,none"],
    "mmlu": ["acc,none"],
    "bbh": ["exact_match,none", "acc,none"],
    "agieval": ["acc,none", "acc_norm,none"],
    "gpqa": ["acc,none", "acc_norm,none"],
    "leaderboard_gpqa_diamond": ["acc,none", "acc_norm,none"],
    "leaderboard_gpqa": ["acc,none", "acc_norm,none"],
    "leaderboard_gpqa_main": ["acc,none", "acc_norm,none"],
    "leaderboard_gpqa_extended": ["acc,none", "acc_norm,none"],
    "truthfulqa_mc2": ["mc2,none", "acc,none"],
    "ifeval": ["prompt_level_strict_acc,none", "inst_level_strict_acc,none", "prompt_level_loose_acc,none"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate multiple models on full lm-eval task sets.")
    parser.add_argument(
        "--model-spec",
        action="append",
        default=[],
        help="Model spec in the form name=path. Repeatable.",
    )
    parser.add_argument(
        "--reuse-fp-results-file",
        default=None,
        help="Optional previous result file whose fp section will be reused.",
    )
    parser.add_argument(
        "--reuse-results-file",
        action="append",
        default=[],
        help="Optional previous result file whose non-duplicated result sections will be reused.",
    )
    parser.add_argument(
        "--allow-missing-fp",
        action="store_true",
        help="Allow writing partial results before fp metrics are available.",
    )
    parser.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated lm-eval task names. Defaults to six representative full-set tasks.",
    )
    parser.add_argument("--out-file", required=True, help="Output JSON path.")
    parser.add_argument("--device", default="cuda:0", help="Execution device.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Model loading dtype.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="lm-eval batch size.")
    parser.add_argument("--max-batch-size", type=int, default=16, help="Maximum auto batch size.")
    parser.add_argument(
        "--task-by-task",
        action="store_true",
        help="Evaluate each top-level task separately and checkpoint after every completed task.",
    )
    parser.add_argument(
        "--interleave-models-by-task",
        action="store_true",
        help="When combined with --task-by-task, rotate across model specs after each task checkpoint.",
    )
    parser.add_argument(
        "--gen-kwargs",
        default=None,
        help="Optional generation kwargs as JSON or comma-separated key=value pairs.",
    )
    parser.add_argument(
        "--max-gen-toks",
        type=int,
        default=None,
        help="Shortcut for gen_kwargs max_gen_toks, useful for generate_until tasks.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for compatibility.",
    )
    parser.add_argument(
        "--lm-eval-include-path",
        action="append",
        default=[],
        help="Optional extra lm-eval task directory. Repeatable.",
    )
    return parser.parse_args()


def parse_scalar_value(value: str) -> Any:
    stripped = value.strip()
    if stripped.lower() == "true":
        return True
    if stripped.lower() == "false":
        return False
    if stripped.lower() == "none" or stripped.lower() == "null":
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def parse_gen_kwargs(value: str | None) -> dict[str, Any]:
    if value is None or not value.strip():
        return {}

    stripped = value.strip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("--gen-kwargs JSON must be an object")
        return parsed

    parsed: dict[str, Any] = {}
    for item in stripped.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --gen-kwargs item: {item}")
        key, raw_value = item.split("=", 1)
        parsed[key.strip()] = parse_scalar_value(raw_value)
    return parsed


def build_gen_kwargs(args: argparse.Namespace) -> dict[str, Any] | None:
    gen_kwargs = parse_gen_kwargs(args.gen_kwargs)
    if args.max_gen_toks is not None:
        gen_kwargs["max_gen_toks"] = args.max_gen_toks
    return gen_kwargs or None


def parse_model_specs(specs: list[str]) -> list[dict[str, str]]:
    parsed: list[dict[str, str]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid model spec: {spec}")
        name, path = spec.split("=", 1)
        parsed.append({"name": name.strip(), "path": path.strip()})
    return parsed


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def patch_quantized_eval_config(model_path: str) -> None:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return

    config = load_json(config_path)
    if config.get("model_type") != "qwen3_5_text":
        return

    quant_config = config.get("quantization_config") or {}
    block_names = quant_config.get("block_name_to_quantize") or []
    if not any(str(name).startswith("model.language_model.layers") for name in block_names):
        return

    quant_config["block_name_to_quantize"] = ["model.layers"]
    config["quantization_config"] = quant_config
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("patched qwen3_5_text quant config for eval: block_name_to_quantize -> model.layers", flush=True)


def patch_lm_eval_in_memory_autocast() -> None:
    import transformers
    from lm_eval.models import huggingface as hf_mod

    if getattr(hf_mod.HFLM, "_autoround_in_memory_autocast_patched", False):
        return

    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                assert attn_mask is not None and labels is not None
                assert transformers.AutoModelForSeq2SeqLM == self.AUTO_MODEL_CLASS
                return self.model(input_ids=inps, attention_mask=attn_mask, labels=labels).logits

            allowed_model_classes = [transformers.AutoModelForCausalLM]
            vision2seq_class = getattr(transformers, "AutoModelForVision2Seq", None)
            if vision2seq_class is not None:
                allowed_model_classes.append(vision2seq_class)
            assert self.AUTO_MODEL_CLASS in allowed_model_classes
            return self.model(inps).logits

    hf_mod.HFLM._model_call = _model_call
    hf_mod.HFLM._autoround_in_memory_autocast_patched = True


def extract_num_examples(n_samples: Any, task_name: str) -> int | None:
    if not isinstance(n_samples, dict):
        return None
    task_samples = n_samples.get(task_name)
    if isinstance(task_samples, dict):
        for key in ("effective", "original"):
            value = task_samples.get(key)
            if isinstance(value, (int, float)):
                return int(value)
    if isinstance(task_samples, (int, float)):
        return int(task_samples)
    return None


def select_primary_metric(task_name: str, task_metrics: dict[str, Any]) -> str:
    preferred = PRIMARY_METRIC_PREFERENCES.get(task_name, [])
    for key in preferred:
        if key in task_metrics:
            return key

    numeric_keys = []
    for key, value in task_metrics.items():
        if key == "alias":
            continue
        if key.endswith("_stderr") or key.endswith(",stderr"):
            continue
        if isinstance(value, (int, float)):
            numeric_keys.append(key)
    if not numeric_keys:
        raise RuntimeError(f"No numeric primary metric found for task {task_name}: {sorted(task_metrics.keys())}")
    numeric_keys.sort()
    return numeric_keys[0]


def evaluate_one_model(
    model_spec: dict[str, str],
    tasks: list[str],
    dtype: torch.dtype,
    device: str,
    batch_size: int,
    max_batch_size: int,
    trust_remote_code: bool,
    transformers_src: str | None,
    gen_kwargs: dict[str, Any] | None,
    lm_eval_include_path: list[str] | None,
) -> dict[str, Any]:
    patch_quantized_eval_config(model_spec["path"])
    tokenizer, model = load_tokenizer_and_model(
        model_path=model_spec["path"],
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    try:
        return evaluate_loaded_model(
            model,
            tokenizer,
            tasks,
            batch_size,
            max_batch_size,
            gen_kwargs,
            lm_eval_include_path,
        )
    finally:
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_loaded_model(
    model: Any,
    tokenizer: Any,
    tasks: list[str],
    batch_size: int,
    max_batch_size: int,
    gen_kwargs: dict[str, Any] | None,
    lm_eval_include_path: list[str] | None,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    patch_lm_eval_in_memory_autocast()
    eval_kwargs: dict[str, Any] = {}
    if gen_kwargs is not None:
        eval_kwargs["gen_kwargs"] = gen_kwargs
    if lm_eval_include_path:
        from lm_eval.tasks import TaskManager

        eval_kwargs["task_manager"] = TaskManager(include_path=lm_eval_include_path)
    result = simple_evaluate_user_model(
        model,
        tokenizer,
        tasks=tasks,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        limit=None,
        log_samples=False,
        **eval_kwargs,
    )

    elapsed_seconds = float(time.perf_counter() - start_time)
    task_metrics: dict[str, Any] = {}
    raw_results = result.get("results", {})
    n_samples = result.get("n-samples", {})
    for task_name in tasks:
        metrics = raw_results[task_name]
        primary_metric = select_primary_metric(task_name, metrics)
        task_metrics[task_name] = {
            "primary_metric": primary_metric,
            "primary_score": float(metrics[primary_metric]),
            "num_examples": extract_num_examples(n_samples, task_name),
            "elapsed_seconds": elapsed_seconds if len(tasks) == 1 else None,
            "raw": metrics,
        }

    return {
        "task_metrics": task_metrics,
        "elapsed_seconds": elapsed_seconds,
    }


def evaluate_model_task_by_task(
    payload: dict[str, Any],
    model_spec: dict[str, str],
    tasks: list[str],
    dtype: torch.dtype,
    device: str,
    batch_size: int,
    max_batch_size: int,
    trust_remote_code: bool,
    transformers_src: str | None,
    gen_kwargs: dict[str, Any] | None,
    lm_eval_include_path: list[str] | None,
    out_file: Path,
    allow_missing_fp: bool,
) -> None:
    patch_quantized_eval_config(model_spec["path"])
    tokenizer, model = load_tokenizer_and_model(
        model_path=model_spec["path"],
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        transformers_src=transformers_src,
    )
    try:
        for task_name in tasks:
            print(f"evaluating {model_spec['name']} task {task_name}", flush=True)
            result_payload = evaluate_loaded_model(
                model=model,
                tokenizer=tokenizer,
                tasks=[task_name],
                batch_size=batch_size,
                max_batch_size=max_batch_size,
                gen_kwargs=gen_kwargs,
                lm_eval_include_path=lm_eval_include_path,
            )
            merge_model_result(payload, model_spec["name"], result_payload, overwrite=True)
            write_checkpoint(payload, out_file, allow_missing_fp)
    finally:
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def available_task_names(model_payload: dict[str, Any], tasks: list[str]) -> list[str]:
    task_metrics = model_payload.get("task_metrics", {})
    return [task_name for task_name in tasks if task_name in task_metrics]


def pending_tasks_for_model(payload: dict[str, Any], model_name: str, tasks: list[str]) -> list[str]:
    existing_payload = payload["results"].get(model_name)
    if has_all_tasks(existing_payload, tasks):
        return []
    completed_tasks = set(available_task_names(existing_payload or {}, tasks))
    return [task_name for task_name in tasks if task_name not in completed_tasks]


def has_all_tasks(model_payload: dict[str, Any] | None, tasks: list[str]) -> bool:
    if model_payload is None:
        return False
    return len(available_task_names(model_payload, tasks)) == len(tasks)


def merge_model_result(
    payload: dict[str, Any], model_name: str, result_payload: dict[str, Any], overwrite: bool = False
) -> None:
    existing = payload["results"].setdefault(model_name, {"task_metrics": {}, "elapsed_seconds": 0.0})
    existing_task_metrics = existing.setdefault("task_metrics", {})
    for task_name, task_payload in result_payload.get("task_metrics", {}).items():
        if overwrite or task_name not in existing_task_metrics:
            existing_task_metrics[task_name] = task_payload

    elapsed_seconds = result_payload.get("elapsed_seconds")
    if isinstance(elapsed_seconds, (int, float)):
        existing["elapsed_seconds"] = float(existing.get("elapsed_seconds") or 0.0) + float(elapsed_seconds)


def finalize_results(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = payload["tasks"]
    fp_metrics = payload["results"]["fp"].get("task_metrics", {})
    fp_scores = {
        task_name: float(fp_metrics[task_name]["primary_score"]) for task_name in tasks if task_name in fp_metrics
    }
    for model_name, model_payload in payload["results"].items():
        task_metrics = model_payload.get("task_metrics", {})
        scored_tasks = [task_name for task_name in tasks if task_name in task_metrics]
        if not scored_tasks:
            continue
        deltas: list[float] = []
        relative_deltas: list[float] = []
        for task_name in scored_tasks:
            metric = task_metrics[task_name]
            score = float(metric["primary_score"])
            if task_name not in fp_scores:
                continue
            fp_score = fp_scores[task_name]
            gap = score - fp_score
            relative_gap = gap / max(abs(fp_score), 1e-12)
            metric["gap_vs_fp"] = gap
            metric["relative_gap_vs_fp"] = relative_gap
            deltas.append(gap)
            relative_deltas.append(relative_gap)
        model_payload["mean_primary_score"] = float(
            sum(float(task_metrics[task_name]["primary_score"]) for task_name in scored_tasks) / len(scored_tasks)
        )
        if deltas:
            model_payload["mean_gap_vs_fp"] = float(sum(deltas) / len(deltas))
            model_payload["mean_relative_gap_vs_fp"] = float(sum(relative_deltas) / len(relative_deltas))
    return payload


def add_mean_scores_without_fp(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = payload["tasks"]
    for model_payload in payload["results"].values():
        task_metrics = model_payload.get("task_metrics", {})
        scored_tasks = [task_name for task_name in tasks if task_name in task_metrics]
        if not scored_tasks:
            continue
        model_payload["mean_primary_score"] = float(
            sum(float(task_metrics[task_name]["primary_score"]) for task_name in scored_tasks) / len(scored_tasks)
        )
    return payload


def write_checkpoint(payload: dict[str, Any], out_file: Path, allow_missing_fp: bool) -> None:
    checkpoint = copy.deepcopy(payload)
    if "fp" in checkpoint["results"]:
        checkpoint = finalize_results(checkpoint)
    elif allow_missing_fp:
        checkpoint = add_mean_scores_without_fp(checkpoint)
    else:
        return
    out_file.write_text(json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def evaluate_models_task_by_task_interleaved(
    payload: dict[str, Any],
    model_specs: list[dict[str, str]],
    tasks: list[str],
    dtype: torch.dtype,
    device: str,
    batch_size: int,
    max_batch_size: int,
    trust_remote_code: bool,
    transformers_src: str | None,
    gen_kwargs: dict[str, Any] | None,
    lm_eval_include_path: list[str] | None,
    out_file: Path,
    allow_missing_fp: bool,
) -> None:
    runnable_specs: list[dict[str, str]] = []
    pending_by_model: dict[str, list[str]] = {}
    for model_spec in model_specs:
        model_name = model_spec["name"]
        pending_tasks = pending_tasks_for_model(payload, model_name, tasks)
        if not pending_tasks:
            print(f"skip reused complete result for {model_name}", flush=True)
            continue
        runnable_specs.append(model_spec)
        pending_by_model[model_name] = pending_tasks
        print(
            f"evaluating {model_name} -> {model_spec['path']} ({len(pending_tasks)} pending tasks, interleaved)",
            flush=True,
        )

    for task_name in tasks:
        for model_spec in runnable_specs:
            if task_name not in pending_by_model[model_spec["name"]]:
                continue
            evaluate_model_task_by_task(
                payload=payload,
                model_spec=model_spec,
                tasks=[task_name],
                dtype=dtype,
                device=device,
                batch_size=batch_size,
                max_batch_size=max_batch_size,
                trust_remote_code=trust_remote_code,
                transformers_src=transformers_src,
                gen_kwargs=gen_kwargs,
                lm_eval_include_path=lm_eval_include_path,
                out_file=out_file,
                allow_missing_fp=allow_missing_fp,
            )


def main() -> None:
    args = parse_args()
    model_specs = parse_model_specs(args.model_spec)
    if not model_specs and not args.reuse_fp_results_file and not args.reuse_results_file:
        raise ValueError("At least one --model-spec or --reuse-fp-results-file is required.")

    if args.trust_remote_code:
        os.environ["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
        datasets_config.HF_DATASETS_TRUST_REMOTE_CODE = True

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    dtype = getattr(torch, args.dtype)
    gen_kwargs = build_gen_kwargs(args)
    lm_eval_include_path = [str(Path(path)) for path in args.lm_eval_include_path]

    payload = {
        "tasks": tasks,
        "models": model_specs,
        "eval_protocol": {
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "max_batch_size": args.max_batch_size,
            "task_by_task": bool(args.task_by_task),
            "gen_kwargs": gen_kwargs,
            "lm_eval_include_path": lm_eval_include_path,
        },
        "results": {},
    }

    reusable_files: list[str | Path] = []
    if out_file.is_file():
        reusable_files.append(out_file)

    if args.reuse_fp_results_file:
        reuse_payload = load_json(args.reuse_fp_results_file)
        if set(reuse_payload.get("tasks", [])) != set(tasks):
            raise RuntimeError("reused fp result file uses different task list")
        merge_model_result(payload, "fp", reuse_payload["results"]["fp"])

    reusable_files.extend(args.reuse_results_file)
    for reuse_results_file in reusable_files:
        reuse_payload = load_json(reuse_results_file)
        if set(reuse_payload.get("tasks", [])) != set(tasks):
            raise RuntimeError("reused result file uses different task list")
        for model_name, result_payload in reuse_payload.get("results", {}).items():
            merge_model_result(payload, model_name, result_payload)

    if args.task_by_task and args.interleave_models_by_task and len(model_specs) > 1:
        evaluate_models_task_by_task_interleaved(
            payload=payload,
            model_specs=model_specs,
            tasks=tasks,
            dtype=dtype,
            device=args.device,
            batch_size=args.batch_size,
            max_batch_size=args.max_batch_size,
            trust_remote_code=args.trust_remote_code,
            transformers_src=args.transformers_src,
            gen_kwargs=gen_kwargs,
            lm_eval_include_path=lm_eval_include_path,
            out_file=out_file,
            allow_missing_fp=args.allow_missing_fp,
        )
    else:
        for model_spec in model_specs:
            model_name = model_spec["name"]
            pending_tasks = pending_tasks_for_model(payload, model_name, tasks)
            if not pending_tasks:
                print(f"skip reused complete result for {model_name}", flush=True)
                continue
            print(f"evaluating {model_name} -> {model_spec['path']} ({len(pending_tasks)} pending tasks)", flush=True)
            if args.task_by_task:
                evaluate_model_task_by_task(
                    payload=payload,
                    model_spec=model_spec,
                    tasks=pending_tasks,
                    dtype=dtype,
                    device=args.device,
                    batch_size=args.batch_size,
                    max_batch_size=args.max_batch_size,
                    trust_remote_code=args.trust_remote_code,
                    transformers_src=args.transformers_src,
                    gen_kwargs=gen_kwargs,
                    lm_eval_include_path=lm_eval_include_path,
                    out_file=out_file,
                    allow_missing_fp=args.allow_missing_fp,
                )
                continue

            result_payload = evaluate_one_model(
                model_spec=model_spec,
                tasks=pending_tasks,
                dtype=dtype,
                device=args.device,
                batch_size=args.batch_size,
                max_batch_size=args.max_batch_size,
                trust_remote_code=args.trust_remote_code,
                transformers_src=args.transformers_src,
                gen_kwargs=gen_kwargs,
                lm_eval_include_path=lm_eval_include_path,
            )
            merge_model_result(payload, model_name, result_payload, overwrite=True)
            write_checkpoint(payload, out_file, args.allow_missing_fp)

    if "fp" not in payload["results"]:
        if not args.allow_missing_fp:
            raise RuntimeError("fp results are missing; include fp model or reuse a previous fp result file")
        finalized = add_mean_scores_without_fp(payload)
        out_file.write_text(json.dumps(finalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return

    finalized = finalize_results(payload)
    out_file.write_text(json.dumps(finalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
