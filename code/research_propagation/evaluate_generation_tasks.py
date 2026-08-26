#!/usr/bin/env python3
"""Evaluate quantized checkpoints on deterministic reasoning/generation tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from research_propagation.evaluate_six_tasks import (
    _jsonable,
    _load_model,
    _patch_hflm_model_call,
)


TASKS = ("gsm8k_cot",)
PRIMARY_METRICS = {
    "gsm8k_cot": ("exact_match,flexible-extract", "exact_match,strict-match"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--loader", choices=("transformers", "gptqmodel"), default="transformers"
    )
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument(
        "--limit",
        type=float,
        help="lm-eval sample limit; omit for the complete benchmark",
    )
    return parser.parse_args()


def _select_primary_metric(task: str, metrics: dict[str, Any]) -> str:
    for metric in PRIMARY_METRICS[task]:
        if metric in metrics:
            return metric
    raise RuntimeError(f"No required generation metric for {task}: {sorted(metrics)}")


def _load_or_initialize(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    if output.is_file():
        payload = json.loads(output.read_text(encoding="utf-8"))
        expected = {
            "model": args.model,
            "model_key": args.model_key,
            "tasks": list(TASKS),
            "loader": args.loader,
            "apply_chat_template": args.apply_chat_template,
            "limit": args.limit,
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
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "apply_chat_template": args.apply_chat_template,
        "limit": args.limit,
        "task_metrics": {},
    }


def _write_payload(payload: dict[str, Any], output: Path) -> None:
    payload["completed_tasks"] = len(payload["task_metrics"])
    payload["complete"] = len(payload["task_metrics"]) == len(TASKS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    output = Path(args.output)
    payload = _load_or_initialize(args, output)
    pending = [task for task in TASKS if task not in payload["task_metrics"]]
    if not pending:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    _patch_hflm_model_call()
    tokenizer, model, loader_wrapper = _load_model(args)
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
    _ = loader_wrapper

    for task in pending:
        started = time.time()
        result = simple_evaluate(
            model=hflm,
            model_args=None,
            tasks=[task],
            batch_size=args.batch_size,
            max_batch_size=args.batch_size,
            limit=args.limit,
            apply_chat_template=args.apply_chat_template,
            log_samples=False,
        )
        metrics = result["results"][task]
        primary_metric = _select_primary_metric(task, metrics)
        n_samples = result.get("n-samples", {}).get(task)
        if isinstance(n_samples, dict):
            n_samples = n_samples.get("effective", n_samples.get("original"))
        payload["task_metrics"][task] = {
            "primary_metric": primary_metric,
            "primary_score": float(metrics[primary_metric]),
            "num_examples": int(n_samples) if n_samples is not None else None,
            "elapsed_seconds": time.time() - started,
            "raw": metrics,
        }
        _write_payload(payload, output)
        print(
            f"completed {task}: {primary_metric}={float(metrics[primary_metric]):.6f}",
            flush=True,
        )

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
