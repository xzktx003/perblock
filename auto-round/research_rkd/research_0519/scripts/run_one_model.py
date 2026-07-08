#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT_0518 = WORKSPACE_ROOT / "research_rkd" / "research_0518"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one model queue for the 2026-05-19 RKD experiment.")
    parser.add_argument("--model-id", required=True, help="Short model id, e.g. qwen3_8b.")
    parser.add_argument("--model", required=True, help="Base FP model path.")
    parser.add_argument("--bits", nargs="+", type=int, default=[2, 3, 4], help="Bit widths to run.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used for child commands.")
    parser.add_argument("--device", default="cuda:0", help="Device visible inside the process.")
    parser.add_argument("--quant-device-map", default="0", help="AutoRound device_map value.")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-max-batch-size", type=int, default=16)
    parser.add_argument("--tasks", default="agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--num-positions", type=int, default=32)
    parser.add_argument("--head-focus-regularization", type=float, default=0.2)
    parser.add_argument("--head-focus-topk", type=int, default=100)
    parser.add_argument("--head-focus-temperature", type=float, default=0.35)
    parser.add_argument("--abnormal-peak-regularization", type=float, default=0.2)
    parser.add_argument("--abnormal-peak-topk", type=int, default=16)
    parser.add_argument("--abnormal-peak-temperature", type=float, default=0.35)
    parser.add_argument("--min-block-weight", type=float, default=0.5)
    parser.add_argument("--max-block-weight", type=float, default=2.0)
    parser.add_argument("--plot-topk", type=int, default=100)
    parser.add_argument("--display-head-topk", type=int, default=100)
    parser.add_argument("--display-temperature", type=float, default=0.35)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--transformers-src", default=None)
    parser.add_argument("--low-gpu-mem-usage", action="store_true")
    parser.add_argument("--force-llm-mode", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def command_with_optional_flag(command: list[str], flag: str, value: str | None) -> None:
    if value:
        command.extend([flag, value])


def maybe_run(command: list[str], expected_output: Path | None, skip_existing: bool) -> None:
    if skip_existing and expected_output is not None and expected_output.exists():
        print(f"skip existing -> {expected_output}", flush=True)
        return
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=str(WORKSPACE_ROOT), check=True)


def add_common_quant_args(command: list[str], args: argparse.Namespace, bit: int) -> None:
    command.extend(
        [
            "--model",
            args.model,
            "--dataset",
            args.dataset,
            "--bits",
            str(bit),
            "--group-size",
            str(args.group_size),
            "--seqlen",
            str(args.seqlen),
            "--nsamples",
            str(args.nsamples),
            "--iters",
            str(args.iters),
            "--batch-size",
            str(args.batch_size),
            "--device-map",
            args.quant_device_map,
            "--output-distribution-temperature",
            str(args.temperature),
            "--output-distribution-topk",
            str(args.topk),
            "--output-distribution-num-positions",
            str(args.num_positions),
        ]
    )
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    if args.low_gpu_mem_usage:
        command.append("--low-gpu-mem-usage")
    if args.force_llm_mode:
        command.append("--force-llm-mode")
    command_with_optional_flag(command, "--transformers-src", args.transformers_src)


def maybe_evaluate_fp(args: argparse.Namespace, fp_eval_file: Path) -> None:
    if args.skip_eval:
        return
    eval_script = SOURCE_ROOT_0518 / "scripts" / "evaluate_full_tasks.py"
    command = [
        args.python,
        str(eval_script),
        "--out-file",
        str(fp_eval_file),
        "--tasks",
        args.tasks,
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--batch-size",
        str(args.eval_batch_size),
        "--max-batch-size",
        str(args.eval_max_batch_size),
        "--model-spec",
        f"fp={args.model}",
    ]
    if args.trust_remote_code:
        command.append("--trust-remote-code")
    command_with_optional_flag(command, "--transformers-src", args.transformers_src)
    maybe_run(command, fp_eval_file, args.skip_existing)


def run_bit(args: argparse.Namespace, bit: int, fp_eval_file: Path) -> None:
    quant_script = SOURCE_ROOT_0518 / "scripts" / "quantize_with_objective.py"
    analyze_script = SOURCE_ROOT_0518 / "scripts" / "analyze_blockwise_overlap.py"
    eval_script = SOURCE_ROOT_0518 / "scripts" / "evaluate_full_tasks.py"
    plot_script = SOURCE_ROOT_0518 / "scripts" / "plot_output_distributions.py"
    prompts_file = RESEARCH_ROOT / "data" / "probe_prompts.json"

    bit_root = RESEARCH_ROOT / "results" / args.model_id / f"bit{bit}"
    model_root = bit_root / "models"
    figure_root = RESEARCH_ROOT / "figures" / args.model_id / f"bit{bit}"
    model_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    mse_model_dir = model_root / "mse"
    objective_model_dir = model_root / "weighted_overlap_head_focus_abnormal_peak"
    blockwise_summary = bit_root / "blockwise_overlap_summary.json"
    blockwise_figure = figure_root / "blockwise_overlap_weights.png"
    block_weights_file = bit_root / "blockwise_overlap_weights.json"
    eval_file = bit_root / "eval.json"
    overlap_summary_file = bit_root / "overlap_summary.json"
    manifest_file = bit_root / "run_manifest.json"

    mse_command = [args.python, str(quant_script), "--output-dir", str(mse_model_dir), "--objective", "mse"]
    add_common_quant_args(mse_command, args, bit)
    maybe_run(mse_command, mse_model_dir / "config.json", args.skip_existing)

    analyze_command = [
        args.python,
        str(analyze_script),
        "--reference-model",
        f"fp={args.model}",
        "--compare-model",
        f"w{bit}_mse={mse_model_dir}",
        "--prompts-file",
        str(prompts_file),
        "--summary-file",
        str(blockwise_summary),
        "--figure-file",
        str(blockwise_figure),
        "--weights-file",
        str(block_weights_file),
        "--weight-source-model",
        f"w{bit}_mse",
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--temperature",
        str(args.temperature),
        "--topk",
        str(args.topk),
        "--num-positions",
        str(args.num_positions),
        "--min-weight",
        str(args.min_block_weight),
        "--max-weight",
        str(args.max_block_weight),
    ]
    if args.trust_remote_code:
        analyze_command.append("--trust-remote-code")
    command_with_optional_flag(analyze_command, "--transformers-src", args.transformers_src)
    maybe_run(analyze_command, block_weights_file, args.skip_existing)

    objective_command = [
        args.python,
        str(quant_script),
        "--output-dir",
        str(objective_model_dir),
        "--objective",
        "dist_overlap",
        "--output-distribution-block-weights-file",
        str(block_weights_file),
        "--output-distribution-head-focus-regularization",
        str(args.head_focus_regularization),
        "--output-distribution-head-focus-topk",
        str(args.head_focus_topk),
        "--output-distribution-head-focus-temperature",
        str(args.head_focus_temperature),
        "--output-distribution-abnormal-peak-regularization",
        str(args.abnormal_peak_regularization),
        "--output-distribution-abnormal-peak-topk",
        str(args.abnormal_peak_topk),
        "--output-distribution-abnormal-peak-temperature",
        str(args.abnormal_peak_temperature),
    ]
    add_common_quant_args(objective_command, args, bit)
    maybe_run(objective_command, objective_model_dir / "config.json", args.skip_existing)

    if not args.skip_eval:
        eval_command = [
            args.python,
            str(eval_script),
            "--out-file",
            str(eval_file),
            "--reuse-fp-results-file",
            str(fp_eval_file),
            "--tasks",
            args.tasks,
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--batch-size",
            str(args.eval_batch_size),
            "--max-batch-size",
            str(args.eval_max_batch_size),
            "--model-spec",
            f"w{bit}_mse={mse_model_dir}",
            "--model-spec",
            f"w{bit}_overlap_peak={objective_model_dir}",
        ]
        if args.trust_remote_code:
            eval_command.append("--trust-remote-code")
        command_with_optional_flag(eval_command, "--transformers-src", args.transformers_src)
        maybe_run(eval_command, eval_file, args.skip_existing)

    if not args.skip_plots:
        plot_command = [
            args.python,
            str(plot_script),
            "--reference-model",
            f"fp={args.model}",
            "--compare-model",
            f"w{bit}_mse={mse_model_dir}",
            "--compare-model",
            f"w{bit}_overlap_peak={objective_model_dir}",
            "--prompts-file",
            str(prompts_file),
            "--out-dir",
            str(figure_root),
            "--summary-file",
            str(overlap_summary_file),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
            "--temperature",
            str(args.temperature),
            "--topk",
            str(args.topk),
            "--plot-topk",
            str(args.plot_topk),
            "--display-head-topk",
            str(args.display_head_topk),
            "--display-temperature",
            str(args.display_temperature),
        ]
        if args.trust_remote_code:
            plot_command.append("--trust-remote-code")
        command_with_optional_flag(plot_command, "--transformers-src", args.transformers_src)
        maybe_run(plot_command, overlap_summary_file, args.skip_existing)

    manifest_payload = {
        "model_id": args.model_id,
        "model": args.model,
        "bit": bit,
        "tasks": [task.strip() for task in args.tasks.split(",") if task.strip()],
        "fp_eval_file": str(fp_eval_file),
        "mse_model_dir": str(mse_model_dir),
        "objective_model_dir": str(objective_model_dir),
        "blockwise_summary": str(blockwise_summary),
        "blockwise_figure": str(blockwise_figure),
        "block_weights_file": str(block_weights_file),
        "eval_file": str(eval_file),
        "overlap_summary_file": str(overlap_summary_file),
        "figure_root": str(figure_root),
        "objective": {
            "main": "dist_overlap",
            "temperature": args.temperature,
            "topk": args.topk,
            "num_positions": args.num_positions,
            "mse_regularization": 0.0,
            "head_focus_regularization": args.head_focus_regularization,
            "head_focus_topk": args.head_focus_topk,
            "head_focus_temperature": args.head_focus_temperature,
            "abnormal_peak_regularization": args.abnormal_peak_regularization,
            "abnormal_peak_topk": args.abnormal_peak_topk,
            "abnormal_peak_temperature": args.abnormal_peak_temperature,
            "block_weight_min": args.min_block_weight,
            "block_weight_max": args.max_block_weight,
        },
        "quantization": {
            "dataset": args.dataset,
            "group_size": args.group_size,
            "seqlen": args.seqlen,
            "nsamples": args.nsamples,
            "iters": args.iters,
            "batch_size": args.batch_size,
            "device": args.device,
            "quant_device_map": args.quant_device_map,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "force_llm_mode": args.force_llm_mode,
        },
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    model_root = RESEARCH_ROOT / "results" / args.model_id
    model_root.mkdir(parents=True, exist_ok=True)
    fp_eval_file = model_root / "fp_eval.json"
    maybe_evaluate_fp(args, fp_eval_file)
    for bit in args.bits:
        run_bit(args, bit, fp_eval_file)


if __name__ == "__main__":
    main()