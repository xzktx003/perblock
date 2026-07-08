#!/usr/bin/env python3
"""W4-MSE with explicit peak lr + cosine scheduler (aligned with LOQ pipeline)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
SCRIPT_DIR = Path(__file__).resolve().parent

for p in (WORKSPACE_ROOT, LEGACY_SCRIPT_DIR, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def get_argv_value(flag: str) -> str | None:
    if flag not in sys.argv:
        return None
    index = sys.argv.index(flag)
    if index + 1 >= len(sys.argv):
        raise ValueError(f"{flag} requires an argument")
    return sys.argv[index + 1]


def maybe_enable_transformers_source_from_argv() -> None:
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


maybe_enable_transformers_source_from_argv()

from auto_round import AutoRound  # noqa: E402
from lr_scheduler_utils import configure_lr_scheduler  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="W4-MSE with scheduled peak lr")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None, help="peak lr; default 1/iters")
    parser.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--eta-min-ratio", type=float, default=0.05)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False

    peak_lr = args.lr if args.lr is not None else 1.0 / args.iters
    configure_lr_scheduler(args.lr_scheduler, args.eta_min_ratio)

    autoround = AutoRound(
        args.model,
        scheme=f"W{args.bits}A16",
        bits=args.bits,
        group_size=args.group_size,
        sym=True,
        dataset=args.dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        lr=peak_lr,
        low_gpu_mem_usage=False,
        trust_remote_code=args.trust_remote_code,
        quantization_objective="mse",
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format="auto_round")

    metadata = {
        "experiment": "research_0609_lr_ablation",
        "experiment_name": args.experiment_name,
        "model": args.model,
        "dataset": args.dataset,
        "objective": "mse",
        "iters": args.iters,
        "peak_lr": peak_lr,
        "lr_scheduler": args.lr_scheduler,
        "eta_min_ratio": args.eta_min_ratio,
    }
    (output_dir / "research_objective_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
