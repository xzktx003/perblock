#!/usr/bin/env python3
"""Run the Qwen3.5 baseline suite through EvalScope 1.4.1.

The benchmark set follows the non-code datasets in the perblock paper's
reference EvalScope setup: ARC-Challenge, ARC-Easy, PIQA, MATH-500, and
GPQA-Diamond. It also supports OpenBookQA. MathQA is intentionally excluded
from this runner's test scope because its generation runtime is excessive.
HumanEval and LiveCodeBench
intentionally require an isolated code-execution sandbox; this runner refuses
to execute generated code when no sandbox is configured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


SAFE_DATASETS = {
    "arc",
    "piqa",
    "math_500",
    "gpqa_diamond",
    "openbookqa",
}
CODE_DATASETS = {"humaneval", "live_code_bench"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["arc", "piqa", "math_500", "gpqa_diamond"],
        choices=sorted(SAFE_DATASETS | CODE_DATASETS),
    )
    parser.add_argument(
        "--arc-subsets",
        nargs="+",
        default=["ARC-Challenge", "ARC-Easy"],
    )
    parser.add_argument("--precision", default="bfloat16")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dataset-hub", choices=["huggingface", "modelscope"], default="huggingface"
    )
    parser.add_argument(
        "--use-sandbox",
        action="store_true",
        help="Require EvalScope's configured execution sandbox for code benchmarks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = list(dict.fromkeys(args.datasets))
    selected_code = CODE_DATASETS.intersection(datasets)
    if selected_code and not args.use_sandbox:
        raise SystemExit(
            "Refusing unsandboxed generated-code execution for "
            f"{sorted(selected_code)}; configure a sandbox and pass --use-sandbox."
        )
    if not args.model.is_dir():
        raise SystemExit(f"model directory does not exist: {args.model}")
    if args.output_dir.exists() and any(
        child.name != "run.log" for child in args.output_dir.iterdir()
    ):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {args.output_dir}")

    from evalscope import TaskConfig, run_task

    if "openbookqa" in datasets:
        # OpenBookQA is not in EvalScope 1.4.1's built-in benchmark registry.
        # Register the standard Hugging Face ``allenai/openbookqa`` main/test
        # adapter before constructing the task; the implementation mirrors the
        # dataset adapter used by the sibling moe_prune evaluation driver.
        import qwen35_evalscope_openbookqa  # noqa: F401

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_args = {
        "model_path": str(args.model),
        "precision": args.precision,
        "device_map": "cuda:0",
        "attn_implementation": "eager",
        "enable_thinking": False,
    }
    dataset_args = {}
    if "arc" in datasets:
        dataset_args["arc"] = {"subset_list": args.arc_subsets}

    task = TaskConfig(
        model=str(args.model),
        model_id=args.model_id,
        eval_type="llm_ckpt",
        model_args=model_args,
        datasets=datasets,
        dataset_args=dataset_args,
        dataset_hub=args.dataset_hub,
        generation_config={"max_tokens": args.max_tokens, "do_sample": False},
        eval_batch_size=args.eval_batch_size,
        limit=args.limit,
        work_dir=str(args.output_dir),
        no_timestamp=True,
        seed=42,
        use_sandbox=args.use_sandbox,
        evalscope_version="1.4.1",
    )
    config_path = args.output_dir / "evalscope_config.json"
    config_path.write_text(
        json.dumps(
            {
                "model": str(args.model),
                "model_id": args.model_id,
                "eval_type": "llm_ckpt",
                "model_args": model_args,
                "datasets": datasets,
                "dataset_args": dataset_args,
                "dataset_hub": args.dataset_hub,
                "generation_config": {"max_tokens": args.max_tokens, "do_sample": False},
                "eval_batch_size": args.eval_batch_size,
                "limit": args.limit,
                "seed": 42,
                "evalscope_version": "1.4.1",
                "use_sandbox": args.use_sandbox,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[qwen35-evalscope] output_dir={task.work_dir}", flush=True)
    print(f"[qwen35-evalscope] model_args={model_args}", flush=True)
    print(f"[qwen35-evalscope] datasets={datasets}; limit={args.limit}", flush=True)
    result = run_task(task)
    print(f"[qwen35-evalscope] completed: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
