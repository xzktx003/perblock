#!/usr/bin/env python3
"""Load a trained SliderQuant state and evaluate it with the repository protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import torch

from public_baselines.run_d2quant_baseline import (
    evaluate_six_tasks,
    evaluate_wikitext2_ppl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--compatibility-patch", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-output-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-batch-size", type=int, default=8)
    parser.add_argument("--ppl-fail-threshold", type=float, default=100.0)
    parser.add_argument("--eval-calibration-samples", type=int, default=2)
    parser.add_argument("--skip-tasks", action="store_true")
    return parser.parse_args()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate(args: argparse.Namespace) -> tuple[str, Path]:
    checkpoint = args.training_output_dir / "slider_parameters.pth"
    for required in (
        args.external_root / "main.py",
        args.compatibility_patch,
        args.config,
        args.model / "config.json",
        args.data_root / "wikitext/traindata/dataset_info.json",
        args.data_root / "wikitext/testdata/dataset_info.json",
        checkpoint,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    actual_commit = subprocess.check_output(
        ["git", "-C", str(args.external_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_commit != args.expected_commit:
        raise RuntimeError(f"SliderQuant commit mismatch: {actual_commit}")
    return actual_commit, checkpoint


def run(args: argparse.Namespace) -> dict[str, Any]:
    actual_commit, checkpoint = _validate(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.external_root))

    import main as slider_main

    protocol = {
        "status": "running",
        "started_at_unix": time.time(),
        "model": str(args.model.resolve()),
        "model_key": args.model_key,
        "source": {
            "repository": "https://github.com/deep-optimization/SliderQuant",
            "commit": actual_commit,
            "compatibility_patch": str(args.compatibility_patch.resolve()),
            "compatibility_patch_sha256": _sha256(args.compatibility_patch),
        },
        "configuration": {
            "method": "SliderQuant official adaptive-window objective",
            "bits": 3,
            "group_size": 128,
            "activation_bits": 16,
            "calibration": "wikitext-2-raw-v1:train",
            "seqlen": 2048,
            "training_config": str(args.config.resolve()),
            "training_config_sha256": _sha256(args.config),
            "eval_calibration_samples": args.eval_calibration_samples,
            "task_batch_size": args.task_batch_size,
            "ppl_fail_threshold": args.ppl_fail_threshold,
        },
        "environment": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "datasets", "lm_eval")
        },
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "bytes": checkpoint.stat().st_size,
            "sha256": _sha256(checkpoint),
            "role": "offline learned SliderQuant parameters; not a deployment payload",
        },
    }
    protocol_path = args.output_dir / "run_protocol.json"
    _write_json(protocol_path, protocol)

    saved_argv = sys.argv
    sys.argv = [
        str(args.external_root / "main.py"),
        "--config",
        str(args.config),
        "--output_dir",
        str(args.output_dir / "load"),
        "--test_mode",
        "--weight_merge",
        "--resume",
        str(checkpoint),
        "--nsamples",
        str(args.eval_calibration_samples),
    ]
    try:
        slider_args = slider_main.parse_arguments()
        lm, _, _, _, _ = slider_main.get_quant_model(slider_args)
    finally:
        sys.argv = saved_argv

    model = lm.model.to(lm.device)
    model.eval()
    model.config.use_cache = False

    ppl_result = evaluate_wikitext2_ppl(
        model,
        lm.tokenizer,
        args.data_root / "wikitext/testdata",
        model_key=args.model_key,
        seqlen=2048,
    )
    _write_json(args.output_dir / "wikitext2_ppl_full.json", ppl_result)
    gate_passed = float(ppl_result["perplexity"]) <= args.ppl_fail_threshold

    task_result = None
    if gate_passed and not args.skip_tasks:
        task_result = evaluate_six_tasks(
            model,
            lm.tokenizer,
            model_name=str(args.model.resolve()),
            model_key=args.model_key,
            output=args.output_dir / "six_tasks_full.json",
            batch_size=args.task_batch_size,
        )

    summary = {
        "status": "complete",
        "model_key": args.model_key,
        "source_commit": actual_commit,
        "ppl_gate_passed": gate_passed,
        "ppl": ppl_result["perplexity"],
        "six_task_macro": (
            None if task_result is None else task_result["macro_average_accuracy"]
        ),
        "checkpoint_saved": True,
        "packed_checkpoint_saved": False,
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
