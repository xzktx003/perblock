#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY_SCRIPT_DIR = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
LEGACY_RESEARCH_ROOT = WORKSPACE_ROOT / "research"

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


def maybe_enable_transformers_source_from_argv() -> None:
    from model_utils import enable_transformers_source, read_model_type

    transformers_src = get_argv_value("--transformers-src")
    model_path = get_argv_value("--model")
    if not transformers_src and model_path:
        model_type = read_model_type(model_path)
        if model_type in {"qwen3", "qwen3_5"}:
            for candidate in (
                LEGACY_RESEARCH_ROOT / "research-20260406" / "third_party" / "transformers_main",
                LEGACY_RESEARCH_ROOT / "research-20260403" / "third_party" / "transformers_main",
            ):
                if candidate.exists():
                    transformers_src = str(candidate)
                    break
    enable_transformers_source(transformers_src)


maybe_enable_transformers_source_from_argv()

from auto_round import AutoRound


def load_block_weights(path: str | None) -> dict[str, float] | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "weights" in payload and isinstance(payload["weights"], dict):
        payload = payload["weights"]
    elif isinstance(payload, dict) and "block_weights" in payload and isinstance(payload["block_weights"], dict):
        payload = payload["block_weights"]
    if not isinstance(payload, dict):
        raise ValueError("block weights file must contain a JSON object or a top-level 'weights' object")
    normalized: dict[str, float] = {}
    for block_name, weight in payload.items():
        normalized_name = str(block_name).strip()
        if not normalized_name:
            raise ValueError("block weights file contains an empty block name")
        normalized[normalized_name] = float(weight)
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a model with a selectable AutoRound tuning objective.")
    parser.add_argument("--model", required=True, help="Base model path.")
    parser.add_argument("--output-dir", required=True, help="Output directory for the quantized checkpoint.")
    parser.add_argument(
        "--dataset",
        default="NeelNanda/pile-10k",
        help="Tuning dataset. Defaults to the official AutoRound recommendation.",
    )
    parser.add_argument("--scheme", default=None, help="Optional AutoRound scheme string, e.g. W4A16.")
    parser.add_argument("--bits", type=int, default=4, help="Weight quantization bits.")
    parser.add_argument("--group-size", type=int, default=128, help="Quantization group size.")
    parser.add_argument("--seqlen", type=int, default=512, help="Sequence length used during tuning.")
    parser.add_argument("--nsamples", type=int, default=128, help="Number of tuning samples.")
    parser.add_argument("--iters", type=int, default=200, help="Number of tuning iterations.")
    parser.add_argument("--batch-size", type=int, default=8, help="Tuning batch size.")
    parser.add_argument("--device-map", default="0", help="Device map passed to AutoRound.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--objective",
        choices=["mse", "dist_overlap"],
        default="mse",
        help="Optimization objective used during block tuning.",
    )
    parser.add_argument(
        "--output-distribution-temperature",
        type=float,
        default=0.7,
        help="Temperature applied before computing the overlap-area objective.",
    )
    parser.add_argument(
        "--output-distribution-secondary-temperature",
        type=float,
        default=0.0,
        help="Optional second temperature for dual-band overlap. 0 disables dual-tau mode.",
    )
    parser.add_argument(
        "--output-distribution-dual-tau-weight",
        type=float,
        default=0.55,
        help="Weight of the primary temperature band when dual-tau overlap is enabled.",
    )
    parser.add_argument(
        "--output-distribution-rank-weighted-overlap",
        action="store_true",
        help="Use FP rank masses as weights inside the top-k overlap band.",
    )
    parser.add_argument(
        "--output-distribution-topk",
        type=int,
        default=256,
        help="Top-k FP ranks kept explicitly when approximating the overlap area.",
    )
    parser.add_argument(
        "--output-distribution-num-positions",
        type=int,
        default=32,
        help="Number of valid token positions sampled per mini-batch for the overlap loss.",
    )
    parser.add_argument(
        "--output-distribution-mse-regularization",
        type=float,
        default=0.0,
        help="Optional hidden-state MSE anchor added to dist_overlap for stability.",
    )
    parser.add_argument(
        "--output-distribution-head-focus-regularization",
        type=float,
        default=0.0,
        help="Optional auxiliary overlap loss on the highest-probability FP tokens.",
    )
    parser.add_argument(
        "--output-distribution-head-focus-topk",
        type=int,
        default=100,
        help="Number of FP head tokens used by the auxiliary head-focused overlap term.",
    )
    parser.add_argument(
        "--output-distribution-head-focus-temperature",
        type=float,
        default=0.35,
        help="Temperature used to sharpen the auxiliary head-focused overlap term.",
    )
    parser.add_argument(
        "--output-distribution-abnormal-peak-regularization",
        type=float,
        default=0.0,
        help="Optional penalty on quantized high-probability peaks that exceed the FP distribution.",
    )
    parser.add_argument(
        "--output-distribution-abnormal-peak-topk",
        type=int,
        default=16,
        help="Number of quantized top-probability tokens checked by the abnormal-peak penalty.",
    )
    parser.add_argument(
        "--output-distribution-abnormal-peak-temperature",
        type=float,
        default=0.35,
        help="Temperature used by the abnormal-peak penalty.",
    )
    parser.add_argument(
        "--output-distribution-block-weights-file",
        default=None,
        help="Optional JSON file mapping block names to positive weights for the dist_overlap objective.",
    )
    parser.add_argument(
        "--concat",
        action="store_true",
        help="Concatenate shorter local samples into fixed-length sequences before tuning.",
    )
    parser.add_argument("--asym", action="store_true", help="Use asymmetric quantization.")
    parser.add_argument(
        "--format",
        default="auto_round",
        help="Output format passed to AutoRound quantize_and_save.",
    )
    parser.add_argument("--low-gpu-mem-usage", action="store_true", help="Enable AutoRound low GPU memory mode.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code.")
    parser.add_argument(
        "--force-llm-mode",
        action="store_true",
        help="Disable AutoRound MLLM detection for text-only models with multimodal-style configs.",
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Optional local transformers source checkout used for model compatibility.",
    )
    return parser.parse_args()


def resolve_dataset_arg(dataset: str, concat: bool) -> str:
    if "concat=" in dataset:
        return dataset
    dataset_path = Path(dataset)
    if concat and dataset_path.exists():
        return f"{dataset}:concat=true"
    if not concat:
        return dataset
    return dataset


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.force_llm_mode:
        import auto_round.autoround as autoround_module

        autoround_module.is_mllm_model = lambda *_, **__: False
        print("forced LLM mode: AutoRound MLLM detection disabled", flush=True)

    scheme = args.scheme or f"W{args.bits}A16"
    dataset = resolve_dataset_arg(args.dataset, args.concat)
    block_weights = load_block_weights(args.output_distribution_block_weights_file)
    autoround = AutoRound(
        args.model,
        scheme=scheme,
        bits=args.bits,
        group_size=args.group_size,
        sym=not args.asym,
        dataset=dataset,
        seqlen=args.seqlen,
        nsamples=args.nsamples,
        iters=args.iters,
        batch_size=args.batch_size,
        device_map=args.device_map,
        seed=args.seed,
        low_gpu_mem_usage=args.low_gpu_mem_usage,
        trust_remote_code=args.trust_remote_code,
        quantization_objective=args.objective,
        output_distribution_temperature=args.output_distribution_temperature,
        output_distribution_secondary_temperature=args.output_distribution_secondary_temperature,
        output_distribution_dual_tau_weight=args.output_distribution_dual_tau_weight,
        output_distribution_rank_weighted_overlap=args.output_distribution_rank_weighted_overlap,
        output_distribution_topk=args.output_distribution_topk,
        output_distribution_num_positions=args.output_distribution_num_positions,
        output_distribution_mse_regularization=args.output_distribution_mse_regularization,
        output_distribution_head_focus_regularization=args.output_distribution_head_focus_regularization,
        output_distribution_head_focus_topk=args.output_distribution_head_focus_topk,
        output_distribution_head_focus_temperature=args.output_distribution_head_focus_temperature,
        output_distribution_abnormal_peak_regularization=args.output_distribution_abnormal_peak_regularization,
        output_distribution_abnormal_peak_topk=args.output_distribution_abnormal_peak_topk,
        output_distribution_abnormal_peak_temperature=args.output_distribution_abnormal_peak_temperature,
        output_distribution_block_weights=block_weights,
    )
    autoround.quantize_and_save(output_dir=str(output_dir), format=args.format)

    metadata = {
        "model": args.model,
        "dataset": dataset,
        "scheme": scheme,
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": not args.asym,
        "seqlen": args.seqlen,
        "nsamples": args.nsamples,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "device_map": args.device_map,
        "seed": args.seed,
        "objective": args.objective,
        "output_distribution_temperature": args.output_distribution_temperature,
        "output_distribution_secondary_temperature": args.output_distribution_secondary_temperature,
        "output_distribution_dual_tau_weight": args.output_distribution_dual_tau_weight,
        "output_distribution_rank_weighted_overlap": args.output_distribution_rank_weighted_overlap,
        "output_distribution_topk": args.output_distribution_topk,
        "output_distribution_num_positions": args.output_distribution_num_positions,
        "output_distribution_mse_regularization": args.output_distribution_mse_regularization,
        "output_distribution_head_focus_regularization": args.output_distribution_head_focus_regularization,
        "output_distribution_head_focus_topk": args.output_distribution_head_focus_topk,
        "output_distribution_head_focus_temperature": args.output_distribution_head_focus_temperature,
        "output_distribution_abnormal_peak_regularization": args.output_distribution_abnormal_peak_regularization,
        "output_distribution_abnormal_peak_topk": args.output_distribution_abnormal_peak_topk,
        "output_distribution_abnormal_peak_temperature": args.output_distribution_abnormal_peak_temperature,
        "output_distribution_block_weights_file": (
            str(Path(args.output_distribution_block_weights_file).resolve())
            if args.output_distribution_block_weights_file
            else None
        ),
        "output_distribution_block_weights": block_weights,
        "force_llm_mode": args.force_llm_mode,
        "format": args.format,
    }
    (output_dir / "research_objective_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()