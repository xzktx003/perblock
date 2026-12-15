#!/usr/bin/env python3
"""Evaluate the repository's six required accuracy tasks with resumable checkpoints."""

from __future__ import annotations

import argparse
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
from qwen35_loader import load_transformers_model


LM_EVAL_VERSION = "0.4.4"


TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)

# lm-eval's legacy task YAMLs use these short Hub names.  Newer
# huggingface_hub versions require dataset repo IDs to include their
# namespace, so normalize only the affected aliases at the datasets boundary.
DATASET_REPOSITORY_ALIASES = {
    "hellaswag": "Rowan/hellaswag",
    "winogrande": "allenai/winogrande",
}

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
    parser.add_argument("--device-map", default=None, help="Transformers device map, e.g. auto for multi-GPU evaluation")
    parser.add_argument("--max-memory-per-gpu", default=None, help="Per-GPU Transformers placement limit, e.g. 24GiB")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--samples-dir", type=Path, help="Save per-document lm_eval outputs for paired comparisons.")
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


def _activate_pinned_lm_eval() -> str:
    """Load the exact lm-eval release recorded in the experiment protocol."""
    project_root = next(
        (
            parent
            for parent in Path(__file__).resolve().parents
            if (parent / "code/research_propagation/vendor/lm_eval_0_4_4/wheel/lm_eval-0.4.4-py3-none-any.whl").is_file()
        ),
        None,
    )
    if project_root is None:
        raise FileNotFoundError("cannot locate the repository-pinned lm-eval wheel")
    package_root = project_root / "code/research_propagation/vendor/lm_eval_0_4_4"
    wheel = package_root / "wheel/lm_eval-0.4.4-py3-none-any.whl"
    site = package_root / "site"
    site.mkdir(parents=True, exist_ok=True)
    with (package_root / "install.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (site / "lm_eval/__init__.py").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--disable-pip-version-check",
                    "--target",
                    str(site),
                    str(wheel),
                ],
                check=True,
            )

    site_string = str(site)
    if site_string in sys.path:
        sys.path.remove(site_string)
    sys.path.insert(0, site_string)

    import lm_eval

    installed_version = metadata.version("lm-eval")
    module_path = Path(lm_eval.__file__).resolve()
    if installed_version != LM_EVAL_VERSION or not module_path.is_relative_to(site.resolve()):
        raise RuntimeError(
            f"six-task evaluation requires lm-eval {LM_EVAL_VERSION}; "
            f"loaded {installed_version} from {module_path}"
        )
    return installed_version


def _select_primary_metric(task: str, metrics: dict[str, Any]) -> str:
    for metric in PRIMARY_METRICS[task]:
        if metric in metrics:
            return metric
    raise RuntimeError(f"No required accuracy metric for {task}: {sorted(metrics)}")


def _patch_legacy_dataset_repo_aliases() -> None:
    """Normalize old one-segment benchmark repo IDs for current Hub clients."""
    import datasets

    if getattr(datasets, "_perblock_dataset_repo_aliases_patched", False):
        return

    original_load_dataset = datasets.load_dataset

    def load_dataset(*args: Any, **kwargs: Any):
        if args:
            path = args[0]
            if isinstance(path, str) and path in DATASET_REPOSITORY_ALIASES:
                args = (DATASET_REPOSITORY_ALIASES[path], *args[1:])
        else:
            path = kwargs.get("path")
            if isinstance(path, str) and path in DATASET_REPOSITORY_ALIASES:
                kwargs["path"] = DATASET_REPOSITORY_ALIASES[path]
        return original_load_dataset(*args, **kwargs)

    datasets.load_dataset = load_dataset
    datasets._perblock_dataset_repo_aliases_patched = True


def _patch_hflm_model_call() -> None:
    from lm_eval.models import huggingface as hf_mod

    if getattr(hf_mod.HFLM, "_perblock_quantized_call_patched", False):
        return

    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                if attn_mask is None or labels is None:
                    raise ValueError("attention mask and labels must be supplied together")
                return self.model(input_ids=inps, attention_mask=attn_mask, labels=labels).logits.to(inps.device)
            return self.model(input_ids=inps, use_cache=False).logits.to(inps.device)

    hf_mod.HFLM._model_call = _model_call
    hf_mod.HFLM._perblock_quantized_call_patched = True


def _limit_lm_eval_bootstrap_workers() -> None:
    """Cap lm_eval's bootstrap pool; full host CPU counts exhaust PID limits."""
    import multiprocessing

    if getattr(multiprocessing, "_perblock_bootstrap_cap_applied", False):
        return
    detected = multiprocessing.cpu_count()
    configured = int(os.environ.get("PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS", "4"))
    if configured < 1:
        raise ValueError("PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS must be positive")
    cap = min(detected, configured)
    multiprocessing.cpu_count = lambda: cap
    multiprocessing._perblock_bootstrap_cap_applied = True


def _load_model(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    dtype = getattr(torch, args.dtype)
    wrapper = None
    if args.loader == "gptqmodel":
        from gptqmodel import GPTQModel

        wrapper = GPTQModel.load(
            args.model,
            device=args.device,
            backend=args.gptq_backend,
            trust_remote_code=args.trust_remote_code,
        )
        tokenizer = wrapper.tokenizer
        model = wrapper.model
    else:
        max_memory = (
            {index: args.max_memory_per_gpu for index in range(torch.cuda.device_count())}
            | {"cpu": "128GiB"}
            if args.max_memory_per_gpu
            else None
        )
        tokenizer, model = load_transformers_model(
            args.model,
            dtype=dtype,
            device=torch.device(args.device),
            trust_remote_code=args.trust_remote_code,
            device_map=args.device_map,
            max_memory=max_memory,
        )
    return tokenizer, model, wrapper


def _load_or_initialize(
    args: argparse.Namespace, output: Path, lm_eval_version: str
) -> dict[str, Any]:
    if output.is_file():
        payload = json.loads(output.read_text(encoding="utf-8"))
        expected = {
            "model": args.model,
            "model_key": args.model_key,
            "tasks": list(TASKS),
            "lm_eval_version": lm_eval_version,
            "dataset_repository_aliases": DATASET_REPOSITORY_ALIASES,
            "loader": args.loader,
            "device_map": args.device_map,
            "max_memory_per_gpu": args.max_memory_per_gpu,
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "samples_dir": str(args.samples_dir.resolve()) if getattr(args, "samples_dir", None) else None,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(f"resume metadata mismatch for {key}: {payload.get(key)!r} != {value!r}")
        return payload
    return {
        "model": args.model,
        "model_key": args.model_key,
        "tasks": list(TASKS),
        "lm_eval_version": lm_eval_version,
        "dataset_repository_aliases": DATASET_REPOSITORY_ALIASES,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend if args.loader == "gptqmodel" else None,
        "device_map": args.device_map,
        "max_memory_per_gpu": args.max_memory_per_gpu,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "task_metrics": {},
        "samples_dir": str(args.samples_dir.resolve()) if getattr(args, "samples_dir", None) else None,
    }


def _write_payload(payload: dict[str, Any], output: Path) -> None:
    scores = [item["primary_score"] for item in payload["task_metrics"].values()]
    payload["macro_average_accuracy"] = sum(scores) / len(scores) if scores else None
    payload["completed_tasks"] = len(scores)
    payload["complete"] = len(scores) == len(TASKS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(args: argparse.Namespace | None = None, *, model_bundle: tuple[Any, Any, Any] | None = None) -> None:
    if args is None:
        args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.max_memory_per_gpu and args.device_map is None:
        raise ValueError("--max-memory-per-gpu requires --device-map")
    lm_eval_version = _activate_pinned_lm_eval()
    output = Path(args.output)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    payload = _load_or_initialize(args, output, lm_eval_version)
    pending = [task for task in TASKS if task not in payload["task_metrics"]]
    if not pending:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    payload.setdefault("dataset_repository_aliases", DATASET_REPOSITORY_ALIASES)
    _patch_legacy_dataset_repo_aliases()
    _patch_hflm_model_call()
    _limit_lm_eval_bootstrap_workers()
    if model_bundle is None:
        tokenizer, model, loader_wrapper = _load_model(args)
    else:
        tokenizer, model, loader_wrapper = model_bundle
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
            log_samples=bool(args.samples_dir),
        )
        metrics = result["results"][task]
        primary_metric = _select_primary_metric(task, metrics)
        n_samples = result.get("n-samples", {}).get(task)
        if isinstance(n_samples, dict):
            n_samples = n_samples.get("effective", n_samples.get("original"))
        if args.samples_dir:
            samples = result.get("samples", {}).get(task)
            if not samples or (n_samples is not None and len(samples) != int(n_samples)):
                raise RuntimeError(f"Missing or incomplete document outputs for {task}")
            args.samples_dir.mkdir(parents=True, exist_ok=True)
            with (args.samples_dir / f"{task}.jsonl").open("w", encoding="utf-8") as stream:
                for sample in samples:
                    stream.write(json.dumps(_jsonable(sample), ensure_ascii=False) + "\n")
        payload["task_metrics"][task] = {
            "primary_metric": primary_metric,
            "primary_score": float(metrics[primary_metric]),
            "num_examples": int(n_samples) if n_samples is not None else None,
            "elapsed_seconds": time.time() - started,
            "raw": metrics,
        }
        payload["physical_gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        payload["device_map"] = args.device_map
        payload["max_memory_per_gpu"] = args.max_memory_per_gpu
        payload["peak_cuda_allocated_bytes"] = (
            torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
        )
        payload["peak_cuda_reserved_bytes"] = (
            torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
        )
        _write_payload(payload, output)
        print(f"completed {task}: {primary_metric}={float(metrics[primary_metric]):.6f}", flush=True)

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
