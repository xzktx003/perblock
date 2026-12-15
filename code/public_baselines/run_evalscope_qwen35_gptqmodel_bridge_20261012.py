#!/usr/bin/env python3
"""Use EvalScope with GPTQModel's native loader for a GPTQ checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=range(8), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--datasets", nargs="+", default=["arc", "piqa", "math_500", "gpqa_diamond"])
    parser.add_argument("--arc-subsets", nargs="+", default=["ARC-Challenge", "ARC-Easy"])
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    args = parser.parse_args()
    if not args.model.is_dir():
        raise SystemExit(f"model directory does not exist: {args.model}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {args.output_dir}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.physical_gpu)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from evalscope import TaskConfig, run_task
    from evalscope.models import modelscope as evalscope_modelscope
    from gptqmodel import GPTQModel, __version__

    target = args.model.resolve()
    wrapper = GPTQModel.load(
        str(target), device_map={"": "cuda:0"}, device="cuda:0",
        backend="torch", trust_remote_code=True,
    )
    quantized_model = wrapper.model
    original_loader = evalscope_modelscope.AutoModelForCausalLM

    class GPTQCheckpointLoader:
        @classmethod
        def from_pretrained(cls, model_name_or_path, *loader_args, **loader_kwargs):
            if Path(str(model_name_or_path)).resolve() == target:
                return quantized_model
            return original_loader.from_pretrained(model_name_or_path, *loader_args, **loader_kwargs)

    evalscope_modelscope.AutoModelForCausalLM = GPTQCheckpointLoader
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task = TaskConfig(
        model=str(target), model_id=args.model_id, eval_type="llm_ckpt",
        model_args={"model_path": str(target), "precision": "bfloat16",
                    "device_map": "cuda:0", "attn_implementation": "eager",
                    "enable_thinking": False},
        datasets=args.datasets,
        dataset_args={"arc": {"subset_list": args.arc_subsets}} if "arc" in args.datasets else {},
        generation_config={"max_tokens": args.max_tokens, "do_sample": False},
        eval_batch_size=args.eval_batch_size, limit=args.limit,
        work_dir=str(args.output_dir), no_timestamp=True, seed=42,
        evalscope_version="1.4.1",
    )
    manifest = {
        "model": str(target), "model_id": args.model_id,
        "physical_gpu": args.physical_gpu, "gptqmodel_version": __version__,
        "loader": "GPTQModel.load; EvalScope dataset/scoring pipeline",
        "datasets": args.datasets, "limit": args.limit, "seed": 42,
        "evalscope_version": "1.4.1",
    }
    (args.output_dir / "gptqmodel_bridge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    result = run_task(task)
    (args.output_dir / "gptqmodel_bridge_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(f"[qwen35-gptqmodel-evalscope] completed: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
