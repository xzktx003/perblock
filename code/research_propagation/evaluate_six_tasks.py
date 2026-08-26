#!/usr/bin/env python3
"""Evaluate the repository's six required accuracy tasks with resumable checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)

PRIMARY_METRICS = {
    "arc_challenge": ("acc_norm,none", "acc,none"),
    "arc_easy": ("acc_norm,none", "acc,none"),
    "hellaswag": ("acc_norm,none", "acc,none"),
    "lambada_openai": ("acc,none",),
    "piqa": ("acc,none", "acc_norm,none"),
    "winogrande": ("acc,none",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _select_primary_metric(task: str, metrics: dict[str, Any]) -> str:
    for metric in PRIMARY_METRICS[task]:
        if metric in metrics:
            return metric
    raise RuntimeError(f"No required accuracy metric for {task}: {sorted(metrics)}")


def _patch_hflm_model_call() -> None:
    from lm_eval.models import huggingface as hf_mod

    if getattr(hf_mod.HFLM, "_perblock_quantized_call_patched", False):
        return

    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                if attn_mask is None or labels is None:
                    raise ValueError("attention mask and labels must be supplied together")
                return self.model(input_ids=inps, attention_mask=attn_mask, labels=labels).logits
            return self.model(input_ids=inps, use_cache=False).logits

    hf_mod.HFLM._model_call = _model_call
    hf_mod.HFLM._perblock_quantized_call_patched = True


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    dtype = getattr(torch, args.dtype)
    wrapper = None
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if args.loader == "gptqmodel":
        from gptqmodel import GPTQModel

        wrapper = GPTQModel.load(
            args.model,
            device=args.device,
            backend=args.gptq_backend,
            trust_remote_code=args.trust_remote_code,
        )
        model = wrapper.model
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            trust_remote_code=args.trust_remote_code,
            low_cpu_mem_usage=True,
        ).to(torch.device(args.device))
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return tokenizer, model, wrapper


def _load_or_initialize(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    if output.is_file():
        payload = json.loads(output.read_text(encoding="utf-8"))
        expected = {
            "model": args.model,
            "model_key": args.model_key,
            "tasks": list(TASKS),
            "loader": args.loader,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(f"resume metadata mismatch for {key}: {payload.get(key)!r} != {value!r}")
        return payload
    return {
        "model": args.model,
        "model_key": args.model_key,
        "tasks": list(TASKS),
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "task_metrics": {},
    }


def _write_payload(payload: dict[str, Any], output: Path) -> None:
    scores = [item["primary_score"] for item in payload["task_metrics"].values()]
    payload["macro_average_accuracy"] = sum(scores) / len(scores) if scores else None
    payload["completed_tasks"] = len(scores)
    payload["complete"] = len(scores) == len(TASKS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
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
    # Keep the native loader wrapper alive for backends that own compiled-kernel state.
    _ = loader_wrapper

    for task in pending:
        started = time.time()
        result = simple_evaluate(
            model=hflm,
            model_args=None,
            tasks=[task],
            batch_size=args.batch_size,
            max_batch_size=args.batch_size,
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
        print(f"completed {task}: {primary_metric}={float(metrics[primary_metric]):.6f}", flush=True)

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
