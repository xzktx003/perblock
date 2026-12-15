#!/usr/bin/env python3
"""Evaluate only BoolQ and MMLU for the pending Llama-series table cells."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from qwen35_loader import load_transformers_model
from research_propagation.evaluate_six_tasks import (
    _jsonable,
    _limit_lm_eval_bootstrap_workers,
    _patch_hflm_model_call,
    _patch_legacy_dataset_repo_aliases,
)


TASKS = ("boolq", "mmlu")

PRIMARY_METRICS = {
    "arc_challenge": ("acc_norm,none", "acc,none"),
    "arc_easy": ("acc_norm,none", "acc,none"),
    "hellaswag": ("acc_norm,none", "acc,none"),
    "lambada_openai": ("acc,none",),
    "piqa": ("acc,none", "acc_norm,none"),
    "boolq": ("acc,none",),
    "mmlu": ("acc,none",),
    "winogrande": ("acc,none",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _primary_metric(task: str, metrics: dict[str, Any]) -> str:
    for metric in PRIMARY_METRICS[task]:
        if metric in metrics:
            return metric
    raise RuntimeError(f"No required accuracy metric for {task}: {sorted(metrics)}")


def _load_or_initialize(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.is_file():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        expected = {
            "model": args.model,
            "model_key": args.model_key,
            "tasks": list(TASKS),
            "num_fewshot": 0,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(
                    f"resume metadata mismatch for {key}: "
                    f"{payload.get(key)!r} != {value!r}"
                )
        return payload
    return {
        "model": args.model,
        "model_key": args.model_key,
        "tasks": list(TASKS),
        "num_fewshot": 0,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "task_metrics": {},
    }


def _write(payload: dict[str, Any], output: Path) -> None:
    scores = [item["primary_score"] for item in payload["task_metrics"].values()]
    payload["macro_average_accuracy"] = sum(scores) / len(scores) if scores else None
    payload["completed_tasks"] = len(scores)
    payload["complete"] = len(scores) == len(TASKS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    output = args.output.resolve()
    payload = _load_or_initialize(args)
    pending = [task for task in TASKS if task not in payload["task_metrics"]]
    if not pending:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _patch_legacy_dataset_repo_aliases()
    _patch_hflm_model_call()
    _limit_lm_eval_bootstrap_workers()
    tokenizer, model = load_transformers_model(
        args.model,
        dtype=getattr(torch, args.dtype),
        device=device,
        trust_remote_code=args.trust_remote_code,
    )
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    hflm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device=args.device,
        dtype=getattr(torch, args.dtype),
        batch_size=args.batch_size,
        max_batch_size=args.batch_size,
    )

    for task in pending:
        started = time.time()
        result = simple_evaluate(
            model=hflm,
            model_args=None,
            tasks=[task],
            num_fewshot=0,
            batch_size=args.batch_size,
            max_batch_size=args.batch_size,
            log_samples=False,
        )
        metrics = result["results"][task]
        metric = _primary_metric(task, metrics)
        n_samples = result.get("n-samples", {}).get(task)
        if isinstance(n_samples, dict):
            n_samples = n_samples.get("effective", n_samples.get("original"))
        payload["task_metrics"][task] = {
            "primary_metric": metric,
            "primary_score": float(metrics[metric]),
            "num_examples": int(n_samples) if n_samples is not None else None,
            "elapsed_seconds": time.time() - started,
            "raw": metrics,
        }
        payload["physical_gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        payload["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
        )
        payload["peak_cuda_reserved_bytes"] = (
            torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
        )
        _write(payload, output)
        print(f"completed {task}: {metric}={float(metrics[metric]):.6f}", flush=True)

    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
