#!/usr/bin/env python3
"""Quantize with overlap+head_focus objective for exp1 biased calibration study.

Key design decisions (per 0528 requirements):
- No temperature scaling (tau=1.0, raw softmax)
- No abnormal peak penalty
- Only overlap area + head focus regularization
- Top-K=64 for area calculation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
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


def maybe_enable_transformers_source():
    from model_utils import enable_transformers_source, read_model_type
    transformers_src = get_argv_value("--transformers-src")
    model_path = get_argv_value("--model")
    if not transformers_src and model_path:
        model_type = read_model_type(model_path)
        if model_type in {"qwen3", "qwen3_5"}:
            for candidate in (
                WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main",
                WORKSPACE_ROOT / "research" / "research-20260403" / "third_party" / "transformers_main",
            ):
                if candidate.exists():
                    transformers_src = str(candidate)
                    break
    enable_transformers_source(transformers_src)


maybe_enable_transformers_source()

from auto_round import AutoRound


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", required=True, help="Calibration dataset path or HF name")
    parser.add_argument("--objective", choices=["mse", "dist_overlap"], default="mse")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--num-positions", type=int, default=32)
    parser.add_argument("--head-focus-regularization", type=float, default=0.15)
    parser.add_argument("--head-focus-topk", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    return parser.parse_args()


def resolve_dataset(dataset: str) -> str:
    p = Path(dataset)
    if p.exists():
        return f"{dataset}:concat=True"
    return dataset


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module
        autoround_module.is_mllm_model = lambda *_, **__: False

    dataset = resolve_dataset(args.dataset)

    kwargs = dict(
        model=args.model,
        scheme=f"W{args.bits}A16",
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        dataset=dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        quantization_objective=args.objective,
    )

    if args.objective == "dist_overlap":
        kwargs.update(
            output_distribution_temperature=1.0,
            output_distribution_secondary_temperature=0.0,
            output_distribution_rank_weighted_overlap=False,
            output_distribution_topk=args.topk,
            output_distribution_num_positions=args.num_positions,
            output_distribution_head_focus_regularization=args.head_focus_regularization,
            output_distribution_head_focus_topk=args.head_focus_topk,
            output_distribution_head_focus_temperature=1.0,
            output_distribution_abnormal_peak_regularization=0.0,
            output_distribution_abnormal_peak_topk=16,
            output_distribution_abnormal_peak_temperature=1.0,
        )

    autoround = AutoRound(**kwargs)
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = {
        "experiment": "exp1_biased_calib",
        "model": args.model,
        "dataset": dataset,
        "objective": args.objective,
        "bits": args.bits,
        "group_size": args.group_size,
        "seqlen": args.seqlen,
        "nsamples": args.nsamples,
        "iters": args.iters,
        "topk": args.topk,
        "head_focus_regularization": args.head_focus_regularization if args.objective == "dist_overlap" else None,
    }
    (output_dir / "exp_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
