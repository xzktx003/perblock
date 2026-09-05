#!/usr/bin/env python3
"""Run pinned D²Quant in memory under the repository's PPL/task protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F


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
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--compatibility-patch", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--num-iters", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-batch-size", type=int, default=8)
    parser.add_argument("--ppl-fail-threshold", type=float, default=100.0)
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--skip-tasks", action="store_true")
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_primary_metric(task: str, metrics: dict[str, Any]) -> str:
    for metric in PRIMARY_METRICS[task]:
        if metric in metrics:
            return metric
    raise RuntimeError(f"No required metric for {task}: {sorted(metrics)}")


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("perblock.d2quant")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False
    handler = logging.FileHandler(log_path)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def _official_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        model=str(args.model),
        w_bits=args.bits,
        w_groupsize=args.group_size,
        backend="gptaq",
        dsq=True,
        dac=True,
        rotate=True,
        groupwise_rot=True,
        rotate_mode="hadamard",
        w_asym=True,
        w_clip=True,
        cal_dataset="wikitext2",
        nsamples=args.num_samples,
        percdamp=0.01,
        num_iters=args.num_iters,
        seed=args.seed,
        hf_token=None,
        asym_calibrate=True,
        w_rtn=False,
        disable_online_had=True,
        int8_down_proj=False,
        act_order=False,
        static_groups=False,
    )


@torch.inference_mode()
def evaluate_wikitext2_ppl(
    model: torch.nn.Module,
    tokenizer: Any,
    dataset_path: Path,
    *,
    model_key: str,
    seqlen: int,
) -> dict[str, Any]:
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))
    encoded = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    segments = encoded.shape[1] // seqlen
    if segments <= 0:
        raise RuntimeError("WikiText-2 test split has no complete evaluation segment")

    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    started = time.time()
    for index in range(segments):
        begin = index * seqlen
        input_ids = encoded[:, begin : begin + seqlen].to(device)
        logits = model(input_ids=input_ids, use_cache=False).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_nll += float(nll)
        total_tokens += shift_labels.numel()
        del input_ids, logits, shift_logits, shift_labels, nll

    mean_nll = total_nll / total_tokens
    return {
        "model_key": model_key,
        "dataset": "wikitext-2-raw-v1:test",
        "seqlen": seqlen,
        "segments": segments,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "elapsed_seconds": time.time() - started,
    }


def _patch_hflm_model_call() -> None:
    from lm_eval.models import huggingface as hf_mod

    if getattr(hf_mod.HFLM, "_perblock_d2quant_call_patched", False):
        return

    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.no_grad():
            if attn_mask is not None or labels is not None:
                if attn_mask is None or labels is None:
                    raise ValueError("attention mask and labels must be supplied together")
                return self.model(
                    input_ids=inps,
                    attention_mask=attn_mask,
                    labels=labels,
                    use_cache=False,
                ).logits
            return self.model(input_ids=inps, use_cache=False).logits

    hf_mod.HFLM._model_call = _model_call
    hf_mod.HFLM._perblock_d2quant_call_patched = True


def evaluate_six_tasks(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    model_name: str,
    model_key: str,
    output: Path,
    batch_size: int,
) -> dict[str, Any]:
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    _patch_hflm_model_call()
    device = str(next(model.parameters()).device)
    payload: dict[str, Any] = {
        "model": model_name,
        "model_key": model_key,
        "tasks": list(TASKS),
        "loader": "in_memory_d2quant",
        "dtype": str(next(model.parameters()).dtype),
        "batch_size": batch_size,
        "task_metrics": {},
    }
    hflm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device=device,
        dtype=next(model.parameters()).dtype,
        batch_size=batch_size,
        max_batch_size=batch_size,
    )
    for task in TASKS:
        started = time.time()
        result = simple_evaluate(
            model=hflm,
            model_args=None,
            tasks=[task],
            batch_size=batch_size,
            max_batch_size=batch_size,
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
        scores = [
            item["primary_score"] for item in payload["task_metrics"].values()
        ]
        payload["macro_average_accuracy"] = sum(scores) / len(scores)
        payload["completed_tasks"] = len(scores)
        payload["complete"] = len(scores) == len(TASKS)
        _write_json(output, payload)
    return payload


def _validate(args: argparse.Namespace) -> str:
    if args.bits != 3 or args.group_size != 128 or args.seqlen != 2048:
        raise ValueError("paper comparison requires W3/G128 and seqlen=2048")
    if args.num_samples <= 0 or args.num_iters <= 0 or args.task_batch_size <= 0:
        raise ValueError("sample, iteration, and batch counts must be positive")
    for required in (
        args.external_root / "d2quant/quantization/pipeline.py",
        args.model / "config.json",
        args.data_root / "wikitext/traindata/dataset_info.json",
        args.data_root / "wikitext/testdata/dataset_info.json",
        args.compatibility_patch,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    actual_commit = subprocess.check_output(
        ["git", "-C", str(args.external_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual_commit != args.expected_commit:
        raise RuntimeError(f"D2Quant commit mismatch: {actual_commit}")
    return actual_commit


def run(args: argparse.Namespace) -> dict[str, Any]:
    actual_commit = _validate(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.external_root))

    import transformers
    from d2quant import config, data, model_utils
    from d2quant.quantization import pipeline
    from d2quant.rotation import transforms

    protocol = {
        "status": "running",
        "started_at_unix": time.time(),
        "model": str(args.model.resolve()),
        "model_key": args.model_key,
        "source": {
            "repository": "https://github.com/XIANGLONGYAN/D2Quant",
            "commit": actual_commit,
            "compatibility_patch": str(args.compatibility_patch.resolve()),
            "compatibility_patch_sha256": _sha256(args.compatibility_patch),
        },
        "configuration": {
            "method": "D2Quant W3 official objective with numerical-stability patch",
            "backend": "GPTAQ",
            "bits": args.bits,
            "group_size": args.group_size,
            "rotation": "QuaRot-style groupwise Hadamard",
            "dsq": True,
            "dac": True,
            "calibration": "wikitext-2-raw-v1:train",
            "num_samples": args.num_samples,
            "seqlen": args.seqlen,
            "dsq_iterations": args.num_iters,
            "seed": args.seed,
            "task_batch_size": args.task_batch_size,
            "ppl_fail_threshold": args.ppl_fail_threshold,
            "dsq_singular_policy": (
                "direct solve for full-rank systems; Moore-Penrose minimum-norm "
                "solution only for rank-deficient 3x3 systems"
            ),
        },
        "environment": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "datasets", "lm_eval")
        },
    }
    protocol_path = args.output_dir / "run_protocol.json"
    _write_json(protocol_path, protocol)
    logger = _setup_logger(args.output_dir / "quantize_debug.log")
    transformers.set_seed(args.seed)
    official_args = _official_args(args)

    timings: dict[str, float] = {}
    started = time.time()
    model = model_utils.get_model(str(args.model), hf_token=None)
    model.eval()
    timings["load_seconds"] = time.time() - started

    started = time.time()
    transforms.fuse_layer_norms(model, official_args)
    transforms.rotate_model(model, official_args)
    config.cleanup_memory(verbose=False)
    timings["rotation_seconds"] = time.time() - started

    calibration_loader = data.get_loaders(
        "wikitext2",
        nsamples=args.num_samples,
        seed=args.seed,
        model=str(args.model),
        seqlen=args.seqlen,
    )
    started = time.time()
    quantizers = pipeline.quantize_model(
        model,
        calibration_loader,
        config.DEV,
        official_args,
        logger,
    )
    timings["quantization_seconds"] = time.time() - started
    quantizer_count = len(quantizers)
    del quantizers, calibration_loader
    config.cleanup_memory(verbose=False)

    expected_biases = len(model.model.layers) + 1
    dac_biases = [
        name
        for name, parameter in model.named_parameters()
        if name.endswith("post_attention_layernorm.bias")
        or name == "model.norm.bias"
    ]
    if len(dac_biases) != expected_biases:
        raise RuntimeError(
            f"DAC bias count mismatch: {len(dac_biases)} != {expected_biases}"
        )

    model.to(config.DEV)
    model.eval()
    model.config.use_cache = False
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model), use_fast=False
    )

    ppl_result = None
    if not args.skip_ppl:
        ppl_result = evaluate_wikitext2_ppl(
            model,
            tokenizer,
            args.data_root / "wikitext/testdata",
            model_key=args.model_key,
            seqlen=args.seqlen,
        )
        _write_json(args.output_dir / "wikitext2_ppl_full.json", ppl_result)

    task_result = None
    gate_passed = (
        ppl_result is None
        or float(ppl_result["perplexity"]) <= args.ppl_fail_threshold
    )
    if not args.skip_tasks and gate_passed:
        task_result = evaluate_six_tasks(
            model,
            tokenizer,
            model_name=str(args.model.resolve()),
            model_key=args.model_key,
            output=args.output_dir / "six_tasks_full.json",
            batch_size=args.task_batch_size,
        )

    summary = {
        "status": "complete",
        "model_key": args.model_key,
        "source_commit": actual_commit,
        "quantizer_count": quantizer_count,
        "dac_bias_count": len(dac_biases),
        "checkpoint_saved": False,
        "ppl_gate_passed": gate_passed,
        "ppl": None if ppl_result is None else ppl_result["perplexity"],
        "six_task_macro": (
            None if task_result is None else task_result["macro_average_accuracy"]
        ),
        "timings": timings,
        "elapsed_seconds": time.time() - protocol["started_at_unix"],
    }
    _write_json(args.output_dir / "summary.json", summary)
    protocol.update(
        {
            "status": "complete",
            "completed_at_unix": time.time(),
            "summary": summary,
        }
    )
    _write_json(protocol_path, protocol)
    return summary


def main() -> None:
    args = parse_args()
    try:
        summary = run(args)
    except Exception as error:
        if args.output_dir.is_dir():
            _write_json(
                args.output_dir / "failure.json",
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
        raise
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
